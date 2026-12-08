"""Đo đầu-cuối FASHN VTON v1.5 trên ảnh DressCode (bench_dc60.jsonl). Pipeline tự chạy DWPose + human parser bên trong,
không tách được nên đo theo 2 cách: tổng (pre+gen) và riêng phần tiền xử lý (gọi các bước tiền xử lý của pipeline nếu có).
Ảnh ra 576x864 (cố định của model), không mask (segmentation_free=True mặc định). garment_photo_type="flat-lay"
(ảnh đồ DressCode là ảnh trải phẳng).
Chạy trong ~/vton_bench bằng .venv_fashn:  python e2e_fashn.py bench_dc60.jsonl res/e2e
"""
import json, os, sys, time

import torch
from PIL import Image
from fashn_vton import TryOnPipeline

lst, root = sys.argv[1], sys.argv[2]
CONFIGS = [(864, 30), (864, 20), (864, 10)]
CAT = {"upper": "tops", "lower": "bottoms", "dress": "one-pieces"}
items = [json.loads(l) for l in open(lst)]
pipe = TryOnPipeline(weights_dir="fashn_weights")
sync = torch.cuda.synchronize


def one(it, steps, out):
    sync(); t0 = time.time()
    r = pipe(person_image=Image.open(it["person"]).convert("RGB"), garment_image=Image.open(it["cloth"]).convert("RGB"),
             category=CAT[it["category"]], garment_photo_type="flat-lay", num_timesteps=steps, seed=42)
    sync(); t1 = time.time()
    r.images[0].save(f"{out}/{it['name']}", quality=95)
    return t1 - t0


for res, steps in CONFIGS:
    out = f"{root}/fashn_{res}_s{steps}"; os.makedirs(out, exist_ok=True)
    one(items[0], steps, out)
    torch.cuda.reset_peak_memory_stats()
    log = open(f"{out}/log.jsonl", "w")
    for it in items:
        tot = one(it, steps, out)
        log.write(json.dumps(dict(name=it["name"], category=it["category"], pre=None, gen=None, total=round(tot, 3))) + "\n")
    json.dump(dict(model="fashn-v1.5", res=res, steps=steps, peak_alloc_gb=torch.cuda.max_memory_allocated() / 1e9,
                   peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9), open(f"{out}/vram.json", "w"))
    print("xong", out, flush=True)
