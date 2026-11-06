"""Sinh ảnh cho cổng quyết định NGAY trên máy Vast (không cần AutoMasker/detectron2): dùng ảnh người/đồ đã cắt 384×512 + mask AutoMasker
đã lưu từ lần chấm mù v2 (~/vton_bench/res/wild/{inputs_512,masks_512}) — giống hệt đầu vào của service, chỉ thiếu bước dán lại ảnh gốc
(bước đó như nhau cho mọi ckpt nên không ảnh hưởng so sánh). Cấu hình: 512, 10 bước, CFG 2,5, seed 42.
Chạy: python gate_infer.py --list wild150.jsonl --root wild --out gate --ckpt orig runs/ft1/step500 runs/ft1/step1000 runs/ft1/final
→ gate/<tên ckpt>/<name>.jpg ; "orig" = ckpt gốc levinna/DeCo-VTON DressCode-512.
"""
import argparse, json, os

import torch
from diffusers.image_processor import VaeImageProcessor
from PIL import Image
from decovton import DeCoVTONPipeline

ap = argparse.ArgumentParser()
ap.add_argument("--list", required=True); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ckpt", nargs="+", required=True)
a = ap.parse_args()
items = [json.loads(l) for l in open(a.list)]
vp = VaeImageProcessor(vae_scale_factor=8)
mp = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True)
for ck in a.ckpt:
    tag = "orig" if ck == "orig" else os.path.basename(ck.rstrip("/"))
    kw = dict(hf_repo="levinna/DeCo-VTON", subfolder="DressCode-512/unet") if ck == "orig" else dict(base_model_path=ck)
    pipe = DeCoVTONPipeline.from_vton_checkpoint(**kw, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    d = f"{a.out}/{tag}"; os.makedirs(d, exist_ok=True)
    for it in items:
        n = it["name"]
        p = vp.preprocess(Image.open(f"{a.root}/inputs_512/p_{n}").convert("RGB"), 512, 384).to("cuda", torch.bfloat16)
        c = vp.preprocess(Image.open(f"{a.root}/inputs_512/c_{n}").convert("RGB"), 512, 384).to("cuda", torch.bfloat16)
        m = mp.preprocess(Image.open(f"{a.root}/masks_512/{n[:-4]}.png"), 512, 384).to("cuda", torch.bfloat16)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            img = pipe(condition_image=torch.cat([p * (m < 0.5), c], dim=2), mask=m, num_inference_steps=10, guidance_scale=2.5,
                       generator=torch.Generator(device="cuda").manual_seed(42), output_type="pil")[0][0]
        img.save(f"{d}/{n}", quality=95)
    del pipe; torch.cuda.empty_cache()
    print("xong", tag, flush=True)
