"""Decision gate: đo chi phí fine-tune IDM-VTON, xuất phát từ checkpoint đã phát hành (yisol/IDM-VTON).

Khác train_xl.py gốc (train lại từ SDXL inpainting + IP-Adapter), ở đây:
- UNet (TryonNet) nạp thẳng từ yisol/IDM-VTON (đã có conv_in 13 kênh và encoder_hid_proj).
- Dữ liệu (VitonHDDataset, gồm augmentation) và cách tính loss lấy nguyên từ train_xl.py.
- GarmentNet, VAE, text/image encoder đóng băng như bản gốc.
Ba chế độ train:
  upblock: chỉ các lớp attention trong up_blocks của TryonNet
  lora   : LoRA (peft) trên to_q/to_k/to_v/to_out.0 của TryonNet
  full   : toàn bộ TryonNet (như train_xl.py)
Đo: VRAM đỉnh (torch.cuda.max_memory_allocated), giây/bước, số tham số train, ước tính giờ/epoch.
Chạy từ thư mục repo IDM-VTON.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.getcwd())  # để import train_xl, src/, ip_adapter/ của repo IDM-VTON

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler
from transformers import (CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer,
                          CLIPVisionModelWithProjection)

from src.unet_hacked_garmnet import UNet2DConditionModel as UNet2DConditionModel_ref
from src.unet_hacked_tryon import UNet2DConditionModel
from train_xl import VitonHDDataset

N_TRAIN_PAIRS = 11647  # VITON-HD train split, để ước tính thời gian một epoch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["upblock", "lora", "full"], required=True)
    p.add_argument("--model", default="yisol/IDM-VTON")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--steps", type=int, default=20, help="số bước được đo (sau warmup)")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--optim", choices=["adamw", "adamw8bit"], default="adamw")
    p.add_argument("--no_grad_ckpt", action="store_true")
    p.add_argument("--price_per_hour", type=float, default=2.7)
    p.add_argument("--out", required=True)
    return p.parse_args()


def select_trainable(unet, args):
    if args.mode == "full":
        unet.requires_grad_(True)
        return
    unet.requires_grad_(False)
    if args.mode == "upblock":
        for name, param in unet.named_parameters():
            if name.startswith("up_blocks") and ".attentions." in name:
                param.requires_grad_(True)
    else:
        from peft import LoraConfig, inject_adapter_in_model
        # Regex: chỉ attention trong các khối down/mid/up của TryonNet, không gắn vào Resampler
        # (encoder_hid_proj) dù nó cũng có lớp tên to_q.
        config = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_rank,
                            target_modules=r".*(down_blocks|mid_block|up_blocks).*\.(to_q|to_k|to_v|to_out\.0)")
        inject_adapter_in_model(config, unet)  # chỉ tham số lora_ có requires_grad


def main():
    args = parse_args()
    # torch 2.0.1 trên H100: backward của mem-efficient attention lỗi ("GET was unable to find an engine"
    # / illegal instruction). Tắt nó, SDPA dùng flash attention (đã kiểm tra: đủ gradient, 0,81 s/bước).
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    device = "cuda"
    half = torch.float16

    noise_scheduler = DDPMScheduler.from_pretrained(args.model, subfolder="scheduler", rescale_betas_zero_snr=True)
    tokenizer = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer_2")
    text_encoder = CLIPTextModel.from_pretrained(args.model, subfolder="text_encoder", torch_dtype=half).to(device)
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(args.model, subfolder="text_encoder_2", torch_dtype=half).to(device)
    vae = AutoencoderKL.from_pretrained(args.model, subfolder="vae", torch_dtype=half).to(device)
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(args.model, subfolder="image_encoder", torch_dtype=half).to(device)
    unet_encoder = UNet2DConditionModel_ref.from_pretrained(args.model, subfolder="unet_encoder", torch_dtype=half).to(device)
    unet = UNet2DConditionModel.from_pretrained(args.model, subfolder="unet").to(device)  # fp32, có tham số train
    for m in (text_encoder, text_encoder_2, vae, image_encoder, unet_encoder):
        m.requires_grad_(False)

    select_trainable(unet, args)
    if not args.no_grad_ckpt:
        unet.enable_gradient_checkpointing()
    unet.train()
    params = [p for p in unet.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in unet.parameters())
    if args.optim == "adamw8bit":
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(params, lr=args.lr, weight_decay=1e-2)
    else:
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)

    dataset = VitonHDDataset(dataroot_path=args.data_dir, phase="train", order="paired", size=(1024, 768))
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=8,
                                         pin_memory=True, drop_last=True)
    height, width = 1024, 768

    def encode_text(captions):
        ids = tokenizer(captions, max_length=tokenizer.model_max_length, padding="max_length",
                        truncation=True, return_tensors="pt").input_ids.to(device)
        ids_2 = tokenizer_2(captions, max_length=tokenizer_2.model_max_length, padding="max_length",
                            truncation=True, return_tensors="pt").input_ids.to(device)
        out = text_encoder(ids, output_hidden_states=True)
        out_2 = text_encoder_2(ids_2, output_hidden_states=True)
        return torch.concat([out.hidden_states[-2], out_2.hidden_states[-2]], dim=-1), out_2[0]

    def train_step(batch):
        # Giống train_xl.py dòng 598–749
        with torch.no_grad():
            def latents(x):
                return vae.encode(x.to(device, dtype=half)).latent_dist.sample() * vae.config.scaling_factor
            model_input = latents(batch["image"])
            masked_latents = latents(batch["im_mask"].reshape(batch["image"].shape))
            mask = F.interpolate(batch["inpaint_mask"].to(device), size=(height // 8, width // 8))
            pose_map = latents(batch["pose_img"])
            noise = torch.randn_like(model_input)
            bsz = model_input.shape[0]
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device)
            noisy = noise_scheduler.add_noise(model_input, noise, timesteps)
            latent_model_input = torch.cat([noisy, mask.to(half), masked_latents, pose_map], dim=1)

            encoder_hidden_states, pooled = encode_text(batch["caption"])
            text_embeds_cloth, _ = encode_text(batch["caption_cloth"])
            add_time_ids = torch.tensor([[height, height, 0, 0, height, height]] * bsz, device=device)
            clip_hidden = image_encoder(batch["cloth"].squeeze(1).to(device, dtype=half),
                                        output_hidden_states=True).hidden_states[-2]
            cloth_latents = latents(batch["cloth_pure"])
            _, reference_features = unet_encoder(cloth_latents, timesteps, text_embeds_cloth, return_dict=False)

        latent_model_input = latent_model_input.float()
        if args.mode != "full":
            # Một số chỗ trong UNet dùng checkpoint kiểu reentrant: nếu đầu vào không cần gradient thì
            # tham số train được (up-block, LoRA) sẽ không nhận gradient. Bật requires_grad cho đầu vào.
            latent_model_input.requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ip_tokens = unet.encoder_hid_proj(clip_hidden.float())
            noise_pred = unet(latent_model_input, timesteps, encoder_hidden_states.float(),
                              added_cond_kwargs={"text_embeds": pooled.float(), "time_ids": add_time_ids,
                                                 "image_embeds": ip_tokens},
                              garment_features=list(reference_features)).sample
        loss = F.mse_loss(noise_pred.float(), noise.float())
        loss.backward()
        if not grad_check:
            # Tự kiểm tra: tỉ lệ tham số train được thực sự nhận gradient (phải là 1.0)
            grad_check.append(sum(p.grad is not None for p in params) / len(params))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return loss.item()

    result = {"mode": args.mode, "batch": args.batch, "optim": args.optim,
              "grad_ckpt": not args.no_grad_ckpt, "lora_rank": args.lora_rank if args.mode == "lora" else None,
              "trainable_params_M": round(n_train / 1e6, 1), "unet_params_M": round(n_total / 1e6, 1),
              "gpu": torch.cuda.get_device_name(0)}
    torch.cuda.synchronize()
    result["vram_after_load_GB"] = round(torch.cuda.memory_allocated() / 2**30, 2)
    torch.cuda.reset_peak_memory_stats()

    step_times, data_times, losses, grad_check = [], [], [], []
    it = iter(loader)
    try:
        for i in range(args.warmup + args.steps):
            t0 = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            t1 = time.perf_counter()
            losses.append(train_step(batch))
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            if i >= args.warmup:
                data_times.append(t1 - t0)
                step_times.append(t2 - t1)
    except torch.cuda.OutOfMemoryError:
        result["oom"] = True

    result["params_with_grad_fraction"] = round(grad_check[0], 3) if grad_check else None
    result["peak_vram_allocated_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    result["peak_vram_reserved_GB"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    if step_times:
        sec = statistics.median(step_times)
        steps_per_epoch = math.ceil(N_TRAIN_PAIRS / args.batch)
        result.update({
            "measured_steps": len(step_times),
            "sec_per_step_median": round(sec, 3),
            "sec_per_step_std": round(statistics.pstdev(step_times), 3),
            "data_wait_sec_median": round(statistics.median(data_times), 3),
            "sec_per_sample": round(sec / args.batch, 3),
            "steps_per_epoch": steps_per_epoch,
            "hours_per_epoch": round(steps_per_epoch * sec / 3600, 2),
            "usd_per_epoch": round(steps_per_epoch * sec / 3600 * args.price_per_hour, 2),
            "loss_first_last": [round(losses[0], 4), round(losses[-1], 4)],
        })
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
