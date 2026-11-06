"""Fine-tune IDM-VTON bằng LoRA trên TryonNet, xuất phát từ checkpoint yisol/IDM-VTON.

Một bước train giống hệt ft_probe.py (đã kiểm chứng trên H100 ở decision gate), tức giống train_xl.py gốc:
loss = MSE(nhiễu dự đoán, nhiễu thật), lr cố định, AdamW, clip grad 1.0. Chỉ tham số LoRA được train.
Thêm so với ft_probe.py:
- train nhiều epoch, lưu LoRA cuối mỗi epoch: <out_dir>/lora_epoch<N>.safetensors (~46 MB);
- lưu trạng thái (LoRA + optimizer + vị trí) mỗi --save_every bước vào <out_dir>/state.pt; chạy lại
  cùng lệnh sẽ tự tiếp tục từ đó (máy Vast bị ngắt không mất hết);
- ghi loss từng bước vào <out_dir>/train_log.csv; dừng ngay nếu loss = NaN/inf.
Chạy từ thư mục repo IDM-VTON.
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.getcwd())  # train_xl, src/ của repo IDM-VTON
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # lora_utils

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler
from transformers import (CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer,
                          CLIPVisionModelWithProjection)

from lora_utils import add_lora, lora_state_dict, save_lora
from src.unet_hacked_garmnet import UNet2DConditionModel as UNet2DConditionModel_ref
from src.unet_hacked_tryon import UNet2DConditionModel
from train_xl import VitonHDDataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yisol/IDM-VTON")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--save_every", type=int, default=500, help="lưu state.pt mỗi N bước")
    p.add_argument("--max_steps", type=int, help="dừng sau N bước (chạy thử)")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=8)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    # torch 2.0.1 trên H100: backward của mem-efficient attention lỗi -> dùng flash (xem ft_probe.py)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    device, half = "cuda", torch.float16

    noise_scheduler = DDPMScheduler.from_pretrained(args.model, subfolder="scheduler", rescale_betas_zero_snr=True)
    tokenizer = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer_2")
    text_encoder = CLIPTextModel.from_pretrained(args.model, subfolder="text_encoder", torch_dtype=half).to(device)
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(args.model, subfolder="text_encoder_2", torch_dtype=half).to(device)
    vae = AutoencoderKL.from_pretrained(args.model, subfolder="vae", torch_dtype=half).to(device)
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(args.model, subfolder="image_encoder", torch_dtype=half).to(device)
    unet_encoder = UNet2DConditionModel_ref.from_pretrained(args.model, subfolder="unet_encoder", torch_dtype=half).to(device)
    unet = UNet2DConditionModel.from_pretrained(args.model, subfolder="unet")
    for m in (text_encoder, text_encoder_2, vae, image_encoder, unet_encoder, unet):
        m.requires_grad_(False)
    add_lora(unet, args.lora_rank)
    unet.to(device)
    unet.enable_gradient_checkpointing()
    unet.train()
    params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    print(f"LoRA r{args.lora_rank}: {sum(p.numel() for p in params) / 1e6:.1f}M tham số train")

    # Tiếp tục từ state.pt nếu có
    state_path = os.path.join(args.out_dir, "state.pt")
    epoch, step_in_epoch, global_step = 0, 0, 0
    if os.path.exists(state_path):
        state = torch.load(state_path, map_location="cpu")
        unet.load_state_dict(state["lora"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        epoch, step_in_epoch, global_step = state["epoch"], state["step_in_epoch"], state["global_step"]
        print(f"Tiếp tục từ epoch {epoch}, bước {step_in_epoch} (tổng {global_step})")
    # Seed theo số bước đã train: chạy tiếp (VD từng epoch một) không lặp lại đúng chuỗi nhiễu/timestep cũ
    random.seed(args.seed + global_step)
    np.random.seed(args.seed + global_step)
    torch.manual_seed(args.seed + global_step)
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    def save_state(epoch, step_in_epoch):
        tmp = state_path + ".tmp"
        torch.save({"lora": lora_state_dict(unet), "optimizer": optimizer.state_dict(), "epoch": epoch,
                    "step_in_epoch": step_in_epoch, "global_step": global_step}, tmp)
        os.replace(tmp, state_path)  # ghi file tạm rồi đổi tên: máy tắt giữa chừng không làm hỏng state cũ

    dataset = VitonHDDataset(dataroot_path=args.data_dir, phase="train", order="paired", size=(1024, 768))
    steps_per_epoch = len(dataset) // args.batch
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
        # Giống ft_probe.py / train_xl.py dòng 598–749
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

        # Checkpoint kiểu reentrant: đầu vào phải cần gradient thì tham số LoRA mới nhận gradient
        latent_model_input = latent_model_input.float().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ip_tokens = unet.encoder_hid_proj(clip_hidden.float())
            noise_pred = unet(latent_model_input, timesteps, encoder_hidden_states.float(),
                              added_cond_kwargs={"text_embeds": pooled.float(), "time_ids": add_time_ids,
                                                 "image_embeds": ip_tokens},
                              garment_features=list(reference_features)).sample
        loss = F.mse_loss(noise_pred.float(), noise.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return loss.item()

    log_path = os.path.join(args.out_dir, "train_log.csv")
    new_log = not os.path.exists(log_path)
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["global_step", "epoch", "step_in_epoch", "loss", "sec"])

    total_steps = args.epochs * steps_per_epoch
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    print(f"{len(dataset)} mẫu, {steps_per_epoch} bước/epoch, tổng {total_steps} bước")
    recent, t_start = [], time.time()
    while epoch < args.epochs and global_step < total_steps:
        # Thứ tự xáo trộn cố định theo (seed, epoch) -> tiếp tục giữa epoch thì bỏ qua đúng các mẫu đã train
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        remaining = order[step_in_epoch * args.batch:]
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, remaining), batch_size=args.batch,
                                             shuffle=False, num_workers=args.num_workers, pin_memory=True,
                                             drop_last=True)
        for batch in loader:
            t0 = time.time()
            loss = train_step(batch)
            if not math.isfinite(loss):
                save_state(epoch, step_in_epoch)
                sys.exit(f"Loss = {loss} ở bước {global_step}: dừng để không tốn tiền GPU vô ích")
            step_in_epoch += 1
            global_step += 1
            log.writerow([global_step, epoch, step_in_epoch, round(loss, 5), round(time.time() - t0, 3)])
            recent.append(loss)
            if global_step % args.log_every == 0:
                log_file.flush()
                rate = (time.time() - t_start) / len(recent)
                print(f"epoch {epoch} bước {step_in_epoch}/{steps_per_epoch} | loss TB {np.mean(recent):.4f} | "
                      f"{rate:.2f} s/bước | còn ~{(total_steps - global_step) * rate / 3600:.2f} h", flush=True)
                recent, t_start = [], time.time()
            if global_step % args.save_every == 0:
                save_state(epoch, step_in_epoch)
            if global_step >= total_steps:
                break
        if step_in_epoch >= steps_per_epoch:  # hết epoch
            save_lora(unet, os.path.join(args.out_dir, f"lora_epoch{epoch + 1}.safetensors"), args.lora_rank)
            epoch, step_in_epoch = epoch + 1, 0
            save_state(epoch, step_in_epoch)
            print(f"Đã lưu lora_epoch{epoch}.safetensors", flush=True)

    save_lora(unet, os.path.join(args.out_dir, "lora_last.safetensors"), args.lora_rank)
    save_state(epoch, step_in_epoch)
    log_file.close()
    print(f"Xong: {global_step} bước. LoRA cuối: {args.out_dir}/lora_last.safetensors")


if __name__ == "__main__":
    main()
