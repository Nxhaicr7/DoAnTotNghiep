"""Đo mức thay đổi NGOÀI vùng mask (vùng lẽ ra phải giữ nguyên) của ảnh thử đồ so với ảnh người gốc (DressCode paired)."""
import glob, os, sys, json
import numpy as np
from PIL import Image, ImageFilter
ROOT = sys.argv[1]; OUT = sys.argv[2]
res = {}
for model in ["idm", "catvton", "fastfit"]:
    for cat in ["upper_body", "lower_body", "dresses"]:
        rows = []
        for p in sorted(glob.glob(f"{ROOT}/results/compare/dc/{model}/{cat}/*.jpg")):
            n = os.path.basename(p)[:-4]
            out = np.asarray(Image.open(p).convert("RGB").resize((768, 1024)), dtype=np.float32)
            gt = np.asarray(Image.open(f"{ROOT}/DressCode/{cat}/images/{n}.jpg").convert("RGB").resize((768, 1024)), dtype=np.float32)
            m = Image.open(f"{ROOT}/compare_data/dc/catvton/{cat}/agnostic_masks/{n}.png").convert("L").resize((768, 1024))
            keep = ~(np.asarray(m.filter(ImageFilter.MaxFilter(31))) > 127)  # nới mask 15 px để bỏ viền
            d = np.abs(out - gt).max(-1)
            rows.append([d[keep].mean(), (d[keep] > 20).mean() * 100,
                         10 * np.log10(255 ** 2 / (((out - gt) ** 2)[keep].mean() + 1e-8)), d[~keep].mean(), keep.mean() * 100])
        a = np.array(rows)
        res[f"{model}/{cat}"] = dict(n=len(a), mae_ngoai=a[:, 0].mean(), pct_px_lech20=a[:, 1].mean(), psnr_ngoai=a[:, 2].mean(),
                                     mae_trong=a[:, 3].mean(), pct_vung_giu=a[:, 4].mean())
        print(model, cat, {k: round(v, 2) for k, v in res[f"{model}/{cat}"].items()})
json.dump(res, open(OUT, "w"), indent=1)
