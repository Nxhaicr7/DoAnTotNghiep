"""So mask gốc (AutoMasker) vs mask theo dáng đồ mới trên ảnh đời thường của chấm mù v2 (wild150.jsonl), chỉ quần/đầm (100 mẫu).
Lưu <out>/<variant>/<name> (ảnh 384×512 sinh ra), <out>/<variant>/masks/, log.jsonl (thời gian, kind/hem đoán), vram.json.
Chạy: ~/vton_bench/.venv_cat/bin/python scripts/tryon_eval/eval_wild.py ~/vton_bench/wild150.jsonl results/tryon_shape_mask [--cats lower,dress] [--labels results/tryon_shape_mask/labels_kind_hem.json]
"""
import argparse, json, os, sys

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../ai-services/tryon-service"))  # tryon.py
from tryon import TryOn
from garment_shape import GarmentShape  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("list"); ap.add_argument("out")
ap.add_argument("--cats", default="lower,dress")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--labels", help="json {tên: {kind, hem}} = thuộc tính catalog; không có thì SigLIP tự đoán")
a = ap.parse_args()
items = [json.loads(l) for l in open(a.list)]
items = [it for it in items if it["category"] in a.cats.split(",")][:a.limit or None]
tr = TryOn()
tr.shape = GarmentShape("cuda")  # đoán kind/hem từ ảnh sản phẩm khi không có nhãn
lab = json.load(open(a.labels)) if a.labels else {}
for variant, sm in (("shape", True), ("base", False)):
    d = f"{a.out}/{variant}"; os.makedirs(f"{d}/masks", exist_ok=True)
    tr(Image.open(items[0]["person"]).convert("RGB"), Image.open(items[0]["cloth"]).convert("RGB"), items[0]["category"], shape_mask=sm)
    torch.cuda.reset_peak_memory_stats()
    with open(f"{d}/log.jsonl", "w") as log:
        for it in items:
            cloth = Image.open(it["cloth"]).convert("RGB")
            l = lab.get(it["name"], {})
            out, info = tr(Image.open(it["person"]).convert("RGB"), cloth, it["category"], kind=l.get("kind"), hem=l.get("hem"), shape_mask=sm)
            guess = tr.shape(cloth, it["category"])[:2] if variant == "shape" else None
            info["gen512"].save(f"{d}/{it['name']}", quality=95)
            info["mask"].save(f"{d}/masks/{it['name'][:-4]}.png")
            if variant == "shape":
                os.makedirs(f"{d}/full", exist_ok=True); out.save(f"{d}/full/{it['name']}", quality=92)
            log.write(json.dumps(dict(name=it["name"], category=it["category"], desc=it.get("desc"), kind=info["kind"], hem=info["hem"], siglip_guess=guess,
                                      **{k: round(info[k], 3) for k in ("mask_s", "gen_s", "total_s")})) + "\n")
    json.dump(dict(peak_alloc_gb=torch.cuda.max_memory_allocated() / 1e9, peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9),
              open(f"{d}/vram.json", "w"))
    print("xong", d, flush=True)
