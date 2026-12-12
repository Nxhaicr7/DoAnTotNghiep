"""Bộ ảnh demo thử đồ: lấy từ chấm mù cuối các mẫu mà CẢ 3 người chấm đều cho ảnh của model đồ án (ft3_a07) là "dùng được",
bỏ đầm (web không hỗ trợ). Mỗi mẫu chép ảnh người (để tải lên web), ảnh đồ, ảnh kết quả đã chấm; kèm ảnh xem nhanh mỗi nhóm.
Đây là ca TỐT NHẤT đã được chọn lọc, không đại diện cho chất lượng trung bình (số chính thức: bảng chấm mù 142 mẫu).
Chạy (gốc repo): python3 scripts/data/make_demo_set.py  → results/demo_tryon/
"""
import collections
import csv
import glob
import json
import os
import shutil

from PIL import Image

D, OUT = "results/final_blind", "results/demo_tryon"
GROUP = {"upper": "ao", "pants": "quan_dai", "skirt": "chan_vay", "shorts": "quan_short"}

key = json.load(open(f"{D}/key.json"))
rows = {r["id"]: r for r in map(json.loads, open(f"{D}/final_pairs.jsonl"))}
catalog = {p["id"]: p for p in map(json.loads, open("train_data/products.jsonl"))}
votes = collections.defaultdict(list)
for fn in glob.glob(f"{D}/ratings/*.csv"):
    for r in csv.DictReader(open(fn)):
        votes[(r["id"], key[r["id"]][r["label"]])].append(int(r["usable"]))

shutil.rmtree(OUT, ignore_errors=True)
picked = collections.defaultdict(list)
for m in sorted(key):
    r = rows[key[m]["id"]]
    v = votes[(m, "ft3_a07")]
    if r["category"] == "dress" or len(v) < 3 or sum(v) != len(v):
        continue
    pid = r["id"].rsplit("_", 1)[-1]
    p = catalog[pid]
    g = GROUP[r["sub"] or "upper"]
    d = f"{OUT}/{g}"
    os.makedirs(d, exist_ok=True)
    files = {"nguoi": r["person"], "do": r["cloth"], "ketqua": f"{D}/out/ft3_a07/{r['id']}.jpg"}
    for k, src in files.items():
        shutil.copy(src, f"{d}/{pid}_{k}.jpg")
    same = os.path.basename(r["cloth"]) == os.path.basename((p["images"]["product"] or [""])[0])
    picked[g].append(dict(nhom=g, product_id=pid, product_type=p["product_type"], gioi_tinh=p["gender"],
                          ten=p["name_vi"] or p["name"], link=f"http://localhost:8083/products/{pid}",
                          anh_nguoi=f"{g}/{pid}_nguoi.jpg", anh_do_trung_anh_chinh_web=same))

H = 220
for g, items in picked.items():
    sheet = Image.new("RGB", (3 * 170 + 20, len(items) * (H + 10)), "white")
    for i, it in enumerate(items):
        for j, k in enumerate(("nguoi", "do", "ketqua")):
            im = Image.open(f"{OUT}/{g}/{it['product_id']}_{k}.jpg").convert("RGB")
            im.thumbnail((165, H))
            sheet.paste(im, (j * 170 + 5, i * (H + 10) + 5))
    sheet.save(f"{OUT}/xem_nhanh_{g}.jpg", quality=85)

with open(f"{OUT}/danh_sach.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(next(iter(picked.values()))[0]))
    w.writeheader()
    for items in picked.values():
        w.writerows(items)
print({g: len(v) for g, v in picked.items()})
