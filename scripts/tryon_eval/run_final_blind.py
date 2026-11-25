"""Sinh ảnh cho CHẤM MÙ CUỐI (PROJECT_STATUS mục 39): ckpt GỐC vs ckpt của đồ án (wise_ft3/a07), đi ĐÚNG đường của app.py
(exif_transpose, mask quần dài khi kind=pants & hem=maxi, dán lại về ảnh gốc, seed 42) → hai bên chỉ khác ckpt.
Lưu <out>/<model>/<id>.jpg (ảnh đầy đủ như người dùng web nhận) + <out>/<model>/log.jsonl; chạy lại thì bỏ qua ảnh đã có.
Chạy (thư mục gốc repo): ~/vton_bench/.venv_cat/bin/python scripts/tryon_eval/run_final_blind.py results/final_blind/final_pairs.jsonl results/final_blind/out
"""
import gc, json, os, sys

import torch
from PIL import Image, ImageOps

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../ai-services/tryon-service"))  # tryon.py
from tryon import DEFAULT_UNET, TryOn

pairs = [json.loads(l) for l in open(sys.argv[1])]
out = sys.argv[2]
for name, unet in (("goc", None), ("ft3_a07", DEFAULT_UNET)):
    d = f"{out}/{name}"; os.makedirs(d, exist_ok=True)
    todo = [p for p in pairs if not os.path.exists(f"{d}/{p['id']}.jpg")]
    if not todo:
        continue
    tr = TryOn(unet_dir=unet)
    with open(f"{d}/log.jsonl", "a") as log:
        for p in todo:
            person = ImageOps.exif_transpose(Image.open(p["person"])).convert("RGB")
            cloth = ImageOps.exif_transpose(Image.open(p["cloth"])).convert("RGB")
            img, info = tr(person, cloth, p["category"], kind=p["kind"], hem=p["hem"],
                           shape_mask=(p["kind"] == "pants" and p["hem"] == "maxi"), seed=42)
            img.save(f"{d}/{p['id']}.jpg", quality=92)
            log.write(json.dumps(dict(id=p["id"], **{k: round(info[k], 3) for k in ("mask_s", "gen_s", "total_s")})) + "\n")
    print("xong", name, len(todo), flush=True)
    del tr; gc.collect(); torch.cuda.empty_cache()
