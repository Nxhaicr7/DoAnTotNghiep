"""FID và KID giữa tập ảnh sinh ra và tập ảnh gốc VITON-HD (dùng clean-fid, giống eval.py của CatVTON).

Khác SSIM/LPIPS (so từng cặp ảnh), FID/KID so HAI PHÂN PHỐI ảnh: đưa từng ảnh qua mạng InceptionV3,
lấy vector đặc trưng 2048 chiều, rồi đo khoảng cách giữa phân phối đặc trưng của ảnh sinh ra và ảnh thật.
Chỉ lấy những ảnh gốc có cùng tên với ảnh sinh ra để hai tập có cùng số lượng.
--height: đưa cả hai tập về cùng chiều cao (LANCZOS, giữ tỉ lệ) trước khi tính, dùng khi so các model
khác độ phân giải. Chạy được trên CPU.
"""
import argparse
import json
import os
import tempfile

import torch
from cleanfid import fid
from PIL import Image


def prepare(src_dir, names, dst_dir, height):
    os.makedirs(dst_dir)
    for name in names:
        src = os.path.join(src_dir, name)
        if height is None:
            os.symlink(os.path.abspath(src), os.path.join(dst_dir, name))
            continue
        img = Image.open(src).convert("RGB")
        if img.height != height:
            img = img.resize((round(img.width * height / img.height), height), Image.LANCZOS)
        img.save(os.path.join(dst_dir, os.path.splitext(name)[0] + ".png"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred_dir", required=True)
    p.add_argument("--gt_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--height", type=int)
    p.add_argument("--num_workers", type=int, default=8)
    args = p.parse_args()

    names = sorted(f for f in os.listdir(args.pred_dir) if f.endswith((".jpg", ".png")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with tempfile.TemporaryDirectory() as tmp:
        pred, gt = os.path.join(tmp, "pred"), os.path.join(tmp, "gt")
        prepare(args.pred_dir, names, pred, args.height)
        prepare(args.gt_dir, names, gt, args.height)
        kwargs = dict(mode="clean", num_workers=args.num_workers, device=device, verbose=False)
        fid_score = fid.compute_fid(pred, gt, **kwargs)
        kid_score = fid.compute_kid(pred, gt, **kwargs)

    summary = {
        "n_images": len(names),
        "height": args.height or "original",
        "fid": round(float(fid_score), 3),
        "kid_x1000": round(float(kid_score) * 1000, 3),
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
