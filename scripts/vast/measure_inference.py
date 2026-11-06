"""Đo lặp VRAM và thời gian suy luận IDM-VTON bằng torch.cuda (theo mục 6.4 của thiết kế).

Dựng pipeline giống inference.py gốc (fp16, 30 bước, guidance 2.0, 1024x768), chạy R lần lặp,
mỗi lần sinh N ảnh test đầu tiên. Giây/ảnh không tính thời gian nạp model; lần lặp đầu là warmup.
Chạy từ thư mục repo IDM-VTON.
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.getcwd())

import torch
from diffusers import AutoencoderKL, DDPMScheduler
from transformers import (AutoTokenizer, CLIPImageProcessor, CLIPTextModel, CLIPTextModelWithProjection,
                          CLIPVisionModelWithProjection)

from inference import VitonHDTestDataset
from src.tryon_pipeline import StableDiffusionXLInpaintPipeline as TryonPipeline
from src.unet_hacked_garmnet import UNet2DConditionModel as UNet2DConditionModel_ref
from src.unet_hacked_tryon import UNet2DConditionModel

NEG = "monochrome, lowres, bad anatomy, worst quality, low quality"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yisol/IDM-VTON")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--n_images", type=int, default=8)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    m, half = args.model, torch.float16

    unet = UNet2DConditionModel.from_pretrained(m, subfolder="unet", torch_dtype=half)
    unet_encoder = UNet2DConditionModel_ref.from_pretrained(m, subfolder="unet_encoder", torch_dtype=half)
    pipe = TryonPipeline.from_pretrained(
        m, unet=unet, unet_encoder=unet_encoder,
        vae=AutoencoderKL.from_pretrained(m, subfolder="vae", torch_dtype=half),
        text_encoder=CLIPTextModel.from_pretrained(m, subfolder="text_encoder", torch_dtype=half),
        text_encoder_2=CLIPTextModelWithProjection.from_pretrained(m, subfolder="text_encoder_2", torch_dtype=half),
        tokenizer=AutoTokenizer.from_pretrained(m, subfolder="tokenizer", use_fast=False),
        tokenizer_2=AutoTokenizer.from_pretrained(m, subfolder="tokenizer_2", use_fast=False),
        image_encoder=CLIPVisionModelWithProjection.from_pretrained(m, subfolder="image_encoder", torch_dtype=half),
        scheduler=DDPMScheduler.from_pretrained(m, subfolder="scheduler"),
        feature_extractor=CLIPImageProcessor(), torch_dtype=half,
    ).to("cuda")

    dataset = VitonHDTestDataset(dataroot_path=args.data_dir, phase="test", order="paired", size=(1024, 768))
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, range(args.n_images)),
                                         batch_size=args.batch, shuffle=False, num_workers=4)

    def generate(sample):
        n = sample["cloth"].shape[0]
        with torch.inference_mode(), torch.cuda.amp.autocast():
            pe, npe, ppe, nppe = pipe.encode_prompt(list(sample["caption"]), num_images_per_prompt=1,
                                                    do_classifier_free_guidance=True, negative_prompt=[NEG] * n)
            pec, _, _, _ = pipe.encode_prompt(list(sample["caption_cloth"]), num_images_per_prompt=1,
                                              do_classifier_free_guidance=False, negative_prompt=[NEG] * n)
            pipe(prompt_embeds=pe, negative_prompt_embeds=npe, pooled_prompt_embeds=ppe,
                 negative_pooled_prompt_embeds=nppe, num_inference_steps=30,
                 generator=torch.Generator("cuda").manual_seed(42), strength=1.0,
                 pose_img=sample["pose_img"], text_embeds_cloth=pec, cloth=sample["cloth_pure"].to("cuda"),
                 mask_image=sample["inpaint_mask"], image=(sample["image"] + 1.0) / 2.0,
                 height=1024, width=768, guidance_scale=2.0,
                 ip_adapter_image=torch.cat([c for c in sample["cloth"]], dim=0))

    torch.cuda.synchronize()
    runs = []
    for r in range(args.repeats + 1):  # lần 0 = warmup
        torch.cuda.reset_peak_memory_stats()
        times = []
        for sample in loader:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            generate(sample)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) / sample["cloth"].shape[0])
        runs.append({"sec_per_image": round(statistics.mean(times), 3),
                     "peak_vram_allocated_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                     "peak_vram_reserved_GB": round(torch.cuda.max_memory_reserved() / 2**30, 2)})
    measured = runs[1:]
    spi = [x["sec_per_image"] for x in measured]
    result = {
        "gpu": torch.cuda.get_device_name(0), "batch": args.batch, "n_images": args.n_images,
        "repeats": args.repeats, "warmup_run": runs[0], "runs": measured,
        "sec_per_image_mean": round(statistics.mean(spi), 3),
        "sec_per_image_std": round(statistics.pstdev(spi), 3),
        "peak_vram_allocated_GB_max": max(x["peak_vram_allocated_GB"] for x in measured),
        "gpu_temp_C_end": int(os.popen("nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader").read() or 0),
        "gpu_clock_MHz_end": int(os.popen("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits").read() or 0),
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
