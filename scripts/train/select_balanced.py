"""Chọn tập train cân bằng theo PROJECT_STATUS mục 25: nam:nữ ≈ 1:1, Aristino ≤ ~1/3 phần nam (ảnh na ná nhau).
Đọc <root>/index.jsonl (prep_deco_data.py) → ghi <root>/index_train.jsonl (dùng) + <root>/index_cut.jsonl (phần cắt, giữ lại không xoá).
Bỏ ảnh "người" thực ra là ảnh cận đồ (mask > --max_mask diện tích ảnh, kiểm mắt 18/10: cận áo, không thấy người) → index_closeup.jsonl.
Quy tắc: giữ mọi cặp không phải Aristino; Aristino lấy ngẫu nhiên (seed 42) tối đa --aristino cặp, chia đều theo loại đồ như tỉ lệ gốc.
Thêm cho ft2 (2026-10-21):
- bỏ cặp áo CỘC tay (sleeve=short từ merge_pairs.py) mà cẳng tay người thấy rõ (forearm_px ≥ 0,02) nhưng gần như không lộ da
  (forearm_skin < 0,3, số đo body_coverage.py) → mặc lớp trong dài tay / nhãn sai → index_layered.jsonl.
  (Đã thử và KHÔNG dùng: "quần dài mà ống chân lộ da" — SCHP nhận quần sáng màu là da; "chụp sau lưng" theo DensePose — ảnh cắt từ eo
  xuống bị nhận nhầm, ~10% đúng. Kiểm mắt 21/10.)
- giới hạn nữ ≤ --max_female (29CM mới làm nữ gấp ~3 nam): giữ hết đầm; chân váy + short ≤ --max_skirt_short (giữ ~20% lower như ft1 —
  vùng mask của chúng có đích là chân trần, nghi là lý do ft1 xoá quần); phần còn lại chia đều áo / quần dài (ft1 thua ở quần nên không
  để quần giảm); phần cắt ghi vào index_cut.jsonl cùng Aristino.
Chạy: python3 scripts/train/select_balanced.py train_data/deco512 [--aristino 830] [--max_female 3500]
"""
import argparse, collections, json, os, random

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--aristino", type=int, default=830, help="≈ 1/3 phần nam: (1.657 nam khác + x)/3 ≥ x → x ≤ 828")
ap.add_argument("--max_mask", type=float, default=0.75)
ap.add_argument("--max_female", type=int, default=3500)
ap.add_argument("--max_skirt_short", type=int, default=450, help="chân váy + short nữ; giữ tỉ lệ ~20%% lower như ft1 (đích là chân trần)")
ap.add_argument("--pairs", default="data/pairs_final_all.jsonl")
a = ap.parse_args()
rows = [json.loads(l) for l in open(f"{a.root}/index.jsonl")]
pkey = lambda p: f"{p['source']}_{p['id']}_{os.path.basename(p['person'])[:-4]}_{os.path.basename(p['cloth'])[:-4]}"
meta = {pkey(p): p for p in map(json.loads, open(a.pairs))}
rows = [r for r in rows if r["key"] in meta]  # cặp đã bị lọc thêm sau khi prep thì bỏ
cov = json.load(open(f"{a.root}/body_coverage.json"))
for r in rows:
    r["sub"] = meta[r["key"]].get("sub") or meta[r["key"]].get("sleeve")


def layered(r):
    d = cov.get(f"{a.root}/{r['key']}/person.jpg", {})
    return r["cat"] == "upper" and r["sub"] == "short" and d.get("forearm_px", 0) >= 0.02 and (d.get("forearm_skin") or 0) < 0.3


lay = [r for r in rows if layered(r)]
rows = [r for r in rows if not layered(r)]
with open(f"{a.root}/index_layered.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in lay)
print(f"bỏ {len(lay)} cặp áo cộc tay mà tay bị che")
area = lambda r: (np.asarray(Image.open(f"{a.root}/{r['key']}/mask.png")) > 127).mean()
close = [r for r in rows if area(r) > a.max_mask]
ck = {r["key"] for r in close}
rows = [r for r in rows if r["key"] not in ck]
with open(f"{a.root}/index_closeup.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in close)
print(f"bỏ {len(close)} ảnh cận đồ (mask > {a.max_mask})")
ari = [r for r in rows if r["source"] == "aristino.com"]
keep = [r for r in rows if r["source"] != "aristino.com"]
random.Random(42).shuffle(ari)
by_cat = collections.defaultdict(list)
for r in ari:
    by_cat[r["cat"]].append(r)
take = []
for cat, rs in by_cat.items():
    take += rs[:round(a.aristino * len(rs) / len(ari))]
cut = [r for r in ari if r not in take]
WOMEN_SHOPS = {"dottie.vn", "nemshop.vn", "marcfashion.vn", "chicland.vn"}  # shop VN đồ nữ; Aristino/Biluxury/Torano = đồ nam
g = lambda r: "nữ" if r.get("gender") == "F" or r["source"] in WOMEN_SHOPS else "nam"
fem = [r for r in keep if g(r) == "nữ"]
if len(fem) > a.max_female:
    rng = random.Random(42)
    dress = [r for r in fem if r["cat"] == "dress"]
    bare = [r for r in fem if r["sub"] in ("skirt", "shorts")]
    rng.shuffle(bare)
    bare = bare[:a.max_skirt_short]
    up = [r for r in fem if r["cat"] == "upper"]
    pants = [r for r in fem if r["sub"] == "pants"]
    rng.shuffle(up); rng.shuffle(pants)
    room = a.max_female - len(dress) - len(bare)
    n_p = min(len(pants), room // 2)
    pick = dress + bare + pants[:n_p] + up[:room - n_p]
    drop = {r["key"] for r in fem} - {r["key"] for r in pick}
    cut += [r for r in keep if r["key"] in drop]
    keep = [r for r in keep if r["key"] not in drop]
with open(f"{a.root}/index_train.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in keep + take)
with open(f"{a.root}/index_cut.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in cut)
sel = keep + take
print(f"train {len(sel)} cặp, cắt {len(cut)}")
print(collections.Counter((g(r), r["cat"]) for r in sel))
print(collections.Counter((g(r), r["cat"], r["sub"]) for r in sel if r["cat"] == "lower"))
print(collections.Counter(r["source"] for r in sel))
