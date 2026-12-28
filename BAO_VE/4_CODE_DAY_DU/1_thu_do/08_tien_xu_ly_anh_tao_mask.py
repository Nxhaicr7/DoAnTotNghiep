"""Chuẩn bị dữ liệu fine-tune DeCo-VTON 512×384 từ pairs_final_all.jsonl (cặp crawl) — CÙNG tiền xử lý với service (ai-services/tryon-service):
  ảnh người: cắt 3:4 quanh khung người (person_box) → 384×512;  ảnh đồ: thu + đệm trắng 384×512;
  AutoMasker (DensePose + SCHP) theo loại đồ → mask.png;  DensePose → dp.png (dùng cho tăng cường mask theo dáng đồ lúc train).
Ghi <out>/<id>/{person.jpg, cloth.jpg, mask.png, dp.png} + <out>/index.jsonl (id, cat, gender, source). Chạy lại thì bỏ qua mẫu đã có.
Bỏ norm_cat = other (bộ nhiều món, dây lưng).
Chạy (gốc repo): ~/vton_bench/.venv_cat/bin/python scripts/train/prep_deco_data.py data/pairs_final_all.jsonl train_data/deco512
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../ai-services/tryon-service"))
import numpy as np
from PIL import Image

from tryon import BENCH, H, MASK_TYPE, W, crop_box, pad_cloth  # noqa: F401 (BENCH: sys.path cho thirdparty)
from thirdparty.cloth_masker import AutoMasker


def person_crop(im, box):
    """Cắt 3:4 lấy tâm ngang ở giữa khung người (ảnh shop hay rộng, người lệch một bên)."""
    w, h = im.size
    x0, y0, x1, y1 = crop_box(w, h)
    cw = x1 - x0
    if box:
        x0 = int(min(max((box[0] + box[2]) / 2 * w - cw / 2, 0), w - cw))
    return im.crop((x0, y0, x0 + cw, y1)).resize((W, H), Image.LANCZOS)


src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
pairs = [json.loads(l) for l in open(src)]
pairs = [p for p in pairs if p["norm_cat"] in MASK_TYPE]
done = {json.loads(l)["key"] for l in open(f"{out}/index.jsonl")} if os.path.exists(f"{out}/index.jsonl") else set()
masker = AutoMasker(densepose_ckpt=f"{BENCH}/cat_ckpt/DensePose", schp_ckpt=f"{BENCH}/cat_ckpt/SCHP", device="cuda")
idx = open(f"{out}/index.jsonl", "a")
for n, p in enumerate(pairs):
    key = f"{p['source']}_{p['id']}_{os.path.basename(p['person'])[:-4]}_{os.path.basename(p['cloth'])[:-4]}"
    if key in done:
        continue
    try:
        person = person_crop(Image.open(p["person"]).convert("RGB"), p.get("person_box"))
        cloth = pad_cloth(Image.open(p["cloth"]).convert("RGB"))
        r = masker(person, MASK_TYPE[p["norm_cat"]])
    except Exception as e:  # ảnh hỏng / không thấy người → bỏ, ghi lý do
        print("lỗi", key, e, flush=True)
        continue
    d = f"{out}/{key}"; os.makedirs(d, exist_ok=True)
    person.save(f"{d}/person.jpg", quality=95); cloth.save(f"{d}/cloth.jpg", quality=95)
    r["mask"].save(f"{d}/mask.png")
    Image.fromarray(np.asarray(r["densepose"]).astype(np.uint8)).resize((W, H), Image.NEAREST).save(f"{d}/dp.png")
    idx.write(json.dumps(dict(key=key, cat=p["norm_cat"], gender=p.get("gender"), source=p["source"])) + "\n"); idx.flush()
    if n % 200 == 0:
        print(f"{n}/{len(pairs)}", flush=True)
print("xong", flush=True)
