"""Lọc lần 2 các cặp (ảnh đồ, ảnh người mặc) do classify_worn_flat.py ghép ra (pairs.jsonl → pairs_clean.jsonl).
Sửa các lỗi kiểm mắt 14/10: ảnh "đồ" thực ra là người bị cắt đầu/chỉ thấy chân, ảnh người có 2 người, ảnh cận chi tiết, ảnh quá nhỏ.

Chạy Keypoint R-CNN MỘT lần trên mỗi ảnh (cache trong <out>/det_cache.json) rồi áp luật:
- cloth_has_person: ảnh đồ có người (thấy đầu, hoặc điểm ≥ 0.97 và thấy ≥ 9 khớp thân/chân) → ảnh "đồ" là người mặc bị cắt.
- person_multi: ảnh người có ≥ 2 người cao ≥ 30% ảnh (điểm > 0.7).
- cloth_small / person_small: cạnh ngắn < --min_cloth / --min_person (DeCo train 512×384 nên 512 là đủ).
- cloth_cropped: vùng đồ chạm ≥ 2 cạnh ảnh (đồ bị cắt/cận chi tiết) hoặc chiếm < 15% / > 95% ảnh.
Đầu ra: <root>/pairs_clean.jsonl, <root>/pairs_rejected.jsonl (có trường reason). In thống kê theo lý do.
Chạy:  ~/vton_bench/.venv_cat/bin/python scripts/data/filter_pairs.py Asia_shops/musinsa VN_shops/haravan/aristino.com ...
"""
import argparse, json, os
from collections import Counter

import numpy as np
import torch
import torchvision
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("roots", nargs="+")
ap.add_argument("--min_cloth", type=int, default=512)
ap.add_argument("--min_person", type=int, default=768)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()

w = torchvision.models.detection.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
det = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=w).eval().to(a.device)
tf = w.transforms()


def fg_mask(arr):
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    return np.abs(arr.astype(np.int16) - np.median(border, 0)).max(-1) > 30


def analyse(path):
    full = Image.open(path).convert("RGB")
    W0, H0 = full.size
    im = full.copy(); im.thumbnail((512, 512))
    arr = np.asarray(im); H, W = arr.shape[:2]
    with torch.no_grad():
        o = det([tf(im).to(a.device)])[0]
    people = []
    for i, s in enumerate(o["scores"].tolist()):
        if s <= 0.5:
            continue
        b = o["boxes"][i].tolist(); vis = (o["keypoints_scores"][i] > 1.0).tolist()
        people.append(dict(score=s, h=(b[3] - b[1]) / H, head=any(vis[0:5]), body=sum(vis[5:17])))
    m = fg_mask(arr)
    touch = sum([m[0].mean() > 0.2, m[-1].mean() > 0.2, m[:, 0].mean() > 0.2, m[:, -1].mean() > 0.2])
    return dict(size=[W0, H0], people=people, touch=int(touch), fg=float(m.mean()))


def reason(p, cache):
    c, pe = cache[p["cloth"]], cache[p["person"]]
    if min(c["size"]) < a.min_cloth:
        return "cloth_small"
    if min(pe["size"]) < a.min_person:
        return "person_small"
    # ngưỡng chỉnh theo kiểm mắt 15/10: áo/quần trải phẳng bị nhận nhầm là người (điểm 0,6–0,9, 4–8 khớp) nếu dùng luật lỏng;
    # người mặc bị cắt đầu thật có điểm ≥ 0,99 và thấy ≥ 10 khớp
    if any(q["head"] or (q["score"] >= 0.97 and q["body"] >= 9) for q in c["people"]):
        return "cloth_has_person"
    if c["touch"] >= 2 or not 0.15 <= c["fg"] <= 0.95:
        return "cloth_cropped"
    if sum(q["score"] > 0.7 and q["h"] >= 0.3 for q in pe["people"]) >= 2:
        return "person_multi"
    return None


total = Counter()
for root in a.roots:
    pairs = [json.loads(l) for l in open(f"{root}/pairs.jsonl")]
    cf = f"{root}/det_cache.json"
    cache = json.load(open(cf)) if os.path.exists(cf) else {}
    for p in pairs:
        for k in ("cloth", "person"):
            if p[k] not in cache:
                try:
                    cache[p[k]] = analyse(p[k])
                except Exception as e:
                    cache[p[k]] = dict(size=[0, 0], people=[], touch=0, fg=0.0, err=str(e)[:80])
    json.dump(cache, open(cf, "w"))
    n = Counter()
    with open(f"{root}/pairs_clean.jsonl", "w") as fc, open(f"{root}/pairs_rejected.jsonl", "w") as fr:
        for p in pairs:
            r = reason(p, cache)
            n[r or "ok"] += 1
            (fr if r else fc).write(json.dumps(dict(p, **({"reason": r} if r else {})), ensure_ascii=False) + "\n")
    print(root, len(pairs), dict(n), flush=True)
    total.update(n)
print("TỔNG", dict(total))
