"""SSIM / LPIPS (paired) giữa ảnh sinh ra và ảnh gốc VITON-HD, kèm VRAM đỉnh và thời gian/ảnh.

Ảnh sinh ra được inference.py lưu cùng tên với ảnh người gốc, nên ghép cặp theo tên file.
SSIM: torchmetrics, ảnh RGB [0,1], mặc định ở độ phân giải của ảnh sinh ra
(--size W H để đưa cả hai ảnh về cùng độ phân giải khi so các model khác độ phân giải).
LPIPS: gói lpips, mạng AlexNet, ảnh [-1,1].
"""
import argparse
import csv
import json
import os

import lpips
import numpy as np
import torch
from PIL import Image
from torchmetrics.image import StructuralSimilarityIndexMeasure


def load(path, size=None):
    img = Image.open(path).convert("RGB")
    if size is not None and img.size != size:
        img = img.resize(size, Image.BICUBIC)
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(255).unsqueeze(0)


def timing(pred_dir, names, start_time, batch):
    # Mỗi batch lưu ảnh xong cùng lúc -> khoảng cách giữa các lần lưu = thời gian sinh ảnh
    mtimes = sorted(os.path.getmtime(os.path.join(pred_dir, n)) for n in names)
    result = {"load_and_first_batch_s": round(mtimes[0] - start_time, 1)}
    if len(mtimes) > batch:
        result["sec_per_image"] = round((mtimes[-1] - mtimes[batch - 1]) / (len(mtimes) - batch), 2)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred_dir", required=True)
    p.add_argument("--gt_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--start_time", type=float)
    p.add_argument("--vram_log")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--size", type=int, nargs=2, metavar=("W", "H"))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device)

    names = sorted(f for f in os.listdir(args.pred_dir) if f.endswith(".jpg"))
    rows = []
    with torch.no_grad():
        for name in names:
            size = tuple(args.size) if args.size else None
            pred = load(os.path.join(args.pred_dir, name), size=size).to(device)
            gt = load(os.path.join(args.gt_dir, name), size=(pred.shape[3], pred.shape[2])).to(device)
            rows.append({
                "image": name,
                "ssim": ssim(pred, gt).item(),
                "lpips": lpips_fn(pred * 2 - 1, gt * 2 - 1).item(),
            })

    with open(os.path.splitext(args.out)[0] + "_per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "ssim", "lpips"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "n_images": len(rows),
        "eval_size": f"{pred.shape[3]}x{pred.shape[2]}",
        "ssim_mean": round(float(np.mean([r["ssim"] for r in rows])), 4),
        "lpips_mean": round(float(np.mean([r["lpips"] for r in rows])), 4),
    }
    if args.vram_log:
        with open(args.vram_log) as f:
            summary["peak_vram_mib"] = max(int(line) for line in f if line.strip().isdigit())
    if args.start_time:
        summary.update(timing(args.pred_dir, names, args.start_time, args.batch))

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
