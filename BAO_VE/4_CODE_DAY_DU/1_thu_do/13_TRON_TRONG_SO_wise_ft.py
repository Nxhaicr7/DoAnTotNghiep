"""Trộn trọng số ckpt fine-tune với ckpt gốc (weight-space ensembling, WiSE-FT — Wortsman et al., CVPR 2022):
  W = W_gốc + α · (W_ft − W_gốc)      α = 0 → ckpt gốc, α = 1 → ckpt fine-tune.
Giữ phần lớn cái học được từ dữ liệu mới mà bớt "quên" (áo tay dài, lệch màu quần, DressCode tụt).
Chạy (gốc repo): ~/vton_bench/.venv_cat/bin/python scripts/train/merge_wise.py runs/ft2/final runs/wise_ft2 0.5 0.7
→ runs/wise_ft2/a05/unet, runs/wise_ft2/a07/unet (bf16, dùng: TryOn(unet_dir="runs/wise_ft2/a07"))
"""
import sys

import torch
from diffusers import UNet2DConditionModel

ft_dir, out, alphas = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3:]]
base = UNet2DConditionModel.from_pretrained("levinna/DeCo-VTON", subfolder="DressCode-512/unet", torch_dtype=torch.float32)
sg = {k: v.clone() for k, v in base.state_dict().items()}
sf = UNet2DConditionModel.from_pretrained(ft_dir, subfolder="unet", torch_dtype=torch.float32).state_dict()
for a in alphas:
    base.load_state_dict({k: sg[k] + a * (sf[k] - sg[k]) for k in sg})
    base.to(torch.bfloat16).save_pretrained(f"{out}/a{round(a * 10):02d}/unet")
    base.to(torch.float32)
    print("lưu", a, flush=True)
