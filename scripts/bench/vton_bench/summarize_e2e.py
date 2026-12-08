"""Tổng hợp đo đầu-cuối trên RTX 4060: thời gian (tiền xử lý / sinh ảnh), VRAM, SSIM/LPIPS theo loại đồ.
SSIM/LPIPS: so với ảnh người gốc DressCode (paired), tính ở 384x512 cho MỌI cấu hình (ảnh 1024 thu nhỏ) để so ngang
giữa 1024 và 512; kèm cột ở độ phân giải gốc của cấu hình. Cùng cách tính với scripts/vast/compute_metrics.py.
Chạy: CUDA_VISIBLE_DEVICES= .venv/bin/python summarize_e2e.py res/e2e bench_dc60.jsonl out.md
"""
import glob, json, os, sys

import lpips
import numpy as np
import torch
from PIL import Image
from torchmetrics.image import StructuralSimilarityIndexMeasure

root, lst, out_md = sys.argv[1], sys.argv[2], sys.argv[3]
items = {json.loads(l)["name"]: json.loads(l) for l in open(lst)}
ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
lp = lpips.LPIPS(net="alex", verbose=False)
# mask tạo ở phần tiền xử lý của CatVTON được dùng chung cho DeCo → cộng thời gian tạo mask của CatVTON cùng độ phân giải
cat_pre = {}


def load(p, size):
    return torch.from_numpy(np.array(Image.open(p).convert("RGB").resize(size, Image.BICUBIC))).permute(2, 0, 1).float().div(255)[None]


rows = []
for d in sorted(glob.glob(f"{root}/*_s*")):
    if not os.path.exists(f"{d}/vram.json"):
        continue
    v = json.load(open(f"{d}/vram.json"))
    log = [json.loads(l) for l in open(f"{d}/log.jsonl") if "error" not in l]
    name = os.path.basename(d)
    if name.startswith("catvton"):
        for r in log:
            cat_pre[(v["res"], r["name"])] = r["pre"]
    for cat in ["upper", "lower", "dress"]:
        L = [r for r in log if r["category"] == cat]
        if not L:
            continue
        pre = [r["pre"] if r.get("pre") is not None else cat_pre.get((v["res"], r["name"]), np.nan) for r in L]
        gen = [r["gen"] if r.get("gen") is not None else r.get("total", np.nan) for r in L]
        s384, l384, sn, ln = [], [], [], []
        for r in L:
            gt = items[r["name"]]["person"]
            pred = f"{d}/{r['name']}"
            with torch.no_grad():
                a, b = load(pred, (384, 512)), load(gt, (384, 512))
                s384.append(ssim(a, b).item()); l384.append(lp(a * 2 - 1, b * 2 - 1).item())
                W, H = Image.open(pred).size
                a, b = load(pred, (W, H)), load(gt, (W, H))
                sn.append(ssim(a, b).item()); ln.append(lp(a * 2 - 1, b * 2 - 1).item())
        rows.append(dict(cfg=name, model=v["model"], res=v["res"], steps=v["steps"], cat=cat, n=len(L),
                         pre=float(np.nanmean(pre)), gen=float(np.mean(gen)), total=float(np.nanmean(pre) + np.mean(gen)),
                         alloc=v["peak_alloc_gb"], reserved=v["peak_reserved_gb"],
                         ssim384=float(np.mean(s384)), lpips384=float(np.mean(l384)), ssim=float(np.mean(sn)), lpips=float(np.mean(ln))))
        print(rows[-1]["cfg"], cat, round(rows[-1]["total"], 2), round(rows[-1]["lpips384"], 4), flush=True)

json.dump(rows, open(out_md.replace(".md", ".json"), "w"), indent=1)
CN = {"upper": "Áo", "lower": "Quần/chân váy", "dress": "Đầm"}
with open(out_md, "w") as f:
    f.write("# Đo đầu-cuối trên RTX 4060 Laptop 8 GB — ảnh DressCode test (paired), 20 cặp/loại\n\n")
    f.write("Thời gian = trung bình giây/ảnh (model đã nạp sẵn, batch 1). Tiền xử lý = tạo mask/pose (DeCo dùng mask AutoMasker "
            "của CatVTON → cộng thời gian đó). VRAM đỉnh trong cả cấu hình (cả model tiền xử lý). SSIM/LPIPS@512 = mọi ảnh thu về "
            "384×512 để so ngang 1024 với 512.\n\n")
    for cat in ["upper", "lower", "dress"]:
        f.write(f"## {CN[cat]}\n\n| Cấu hình | Tổng (s) | Tiền xử lý | Sinh ảnh | VRAM alloc/reserved (GB) | SSIM@512↑ | LPIPS@512↓ | SSIM gốc | LPIPS gốc |\n|---|---|---|---|---|---|---|---|---|\n")
        for r in sorted([r for r in rows if r["cat"] == cat], key=lambda r: r["total"]):
            f.write(f"| {r['cfg']} | **{r['total']:.2f}** | {r['pre']:.2f} | {r['gen']:.2f} | {r['alloc']:.2f} / {r['reserved']:.2f} | "
                    f"{r['ssim384']:.4f} | {r['lpips384']:.4f} | {r['ssim']:.4f} | {r['lpips']:.4f} |\n")
        f.write("\n")
print("xong", out_md)
