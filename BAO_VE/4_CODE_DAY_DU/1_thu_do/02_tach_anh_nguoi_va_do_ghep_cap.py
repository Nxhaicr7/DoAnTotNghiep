"""Phân loại ảnh sản phẩm đã crawl thành: ảnh NGƯỜI MẶC (worn) / ảnh ĐỒ TRẢI PHẲNG-ghost (flat) / ảnh CẬN chi tiết (detail),
rồi ghép cặp (ảnh đồ, ảnh người mặc) cho từng sản phẩm để làm dữ liệu train thử đồ.

- Người: Keypoint R-CNN (torchvision, COCO, 17 khớp). worn khi có người điểm > 0.9 VÀ thấy đủ khớp theo loại đồ (áo: vai+hông;
  quần: hông+gối; đầm: vai+hông+gối) VÀ quay mặt trước (vai trái nằm bên phải ảnh). Bản đầu dùng Faster R-CNN chỉ phát hiện
  người → nhầm ảnh ghost/manocanh thành người mặc, nhận cả ảnh chụp lưng (kiểm mắt 12/10).
  Có người nhưng thiếu khớp / quay lưng → worn_bad (bỏ).
- Đồ trải phẳng có nhiều món (VD 4 màu xếp cạnh nhau: nhiều mảng rời lớn) → multi (bỏ).
- Không có người: tách nền bằng màu viền ảnh; vùng đồ chạm ≥ 2 cạnh ảnh → detail (ảnh cận vải/chi tiết), ngược lại → flat.
- Ghép cặp: mỗi ảnh worn chọn ảnh flat có màu trung bình (vùng đồ) gần màu vùng giữa người nhất (lọc đồ nhiều màu);
  bỏ cặp nếu khoảng cách màu > --max_color.
Đầu vào: thư mục có img/<id>/<k>.jpg + meta.jsonl (crawl_musinsa.py / crawl_haravan.py). Đầu ra: <dir>/labels.jsonl, pairs.jsonl
Chạy bằng venv có torch+torchvision (VD ~/vton_bench/.venv_cat):  python classify_worn_flat.py Asia_shops/musinsa
"""
import argparse, glob, json, os

import numpy as np
import torch
import torchvision
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--min_person", type=float, default=0.55)
ap.add_argument("--max_color", type=float, default=30.0)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()

import cv2
w = torchvision.models.detection.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
det = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=w).eval().to(a.device)
tf = w.transforms()
NEED = {"upper": [5, 6, 11, 12], "lower": [11, 12, 13, 14], "dress_skirt": [5, 6, 11, 12, 13, 14], "dress": [5, 6, 11, 12, 13, 14]}


def fg_mask(arr):
    """Tách nền: màu nền = trung vị viền ảnh; điểm ảnh khác nền > 30 → đồ."""
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    bg = np.median(border, 0)
    return np.abs(arr.astype(np.int16) - bg).max(-1) > 30


def classify(path, cat):
    im = Image.open(path).convert("RGB"); im.thumbnail((512, 512))
    arr = np.asarray(im); H, W = arr.shape[:2]
    with torch.no_grad():
        o = det([tf(im).to(a.device)])[0]
    idx = [i for i, s in enumerate(o["scores"]) if s > 0.5]
    if idx:
        i = max(idx, key=lambda i: float(o["boxes"][i][3] - o["boxes"][i][1]))
        b = o["boxes"][i].tolist(); kp = o["keypoints"][i]; vis = (o["keypoints_scores"][i] > 1.0).tolist()
        # người thật phải có đầu (mũi/mắt/tai) hoặc — với quần — thấy cổ chân; áo ghost/manocanh không có
        real = any(vis[0:5]) or (cat == "lower" and (vis[15] or vis[16]))
        if real:
            need = NEED.get(cat, [5, 6, 11, 12])
            front = bool(vis[5] and vis[6] and kp[5][0] > kp[6][0]) or bool(vis[11] and vis[12] and kp[11][0] > kp[12][0])
            if float(o["scores"][i]) > 0.9 and all(vis[j] for j in need) and front and (b[3] - b[1]) / H >= a.min_person:
                x0, y0, x1, y1 = map(int, b)  # màu vùng giữa người (thân)
                cy0, cy1 = y0 + (y1 - y0) // 4, y0 + (y1 - y0) * 3 // 4
                cx0, cx1 = x0 + (x1 - x0) // 4, x0 + (x1 - x0) * 3 // 4
                return dict(type="worn", box=[x0 / W, y0 / H, x1 / W, y1 / H],
                            color=arr[cy0:cy1, cx0:cx1].reshape(-1, 3).mean(0).tolist())
            return dict(type="worn_bad")
    m = fg_mask(arr)
    if m.mean() < 0.05:
        return dict(type="other")
    touch = sum([m[0].mean() > 0.2, m[-1].mean() > 0.2, m[:, 0].mean() > 0.2, m[:, -1].mean() > 0.2])
    if touch >= 2:
        return dict(type="detail")
    n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    big = [x for x in st[1:, cv2.CC_STAT_AREA] if x > 0.05 * m.sum()]
    if len(big) > 1:
        return dict(type="multi")
    return dict(type="flat", color=arr[m].mean(0).tolist(), fg=float(m.mean()))


metas = {}
for l in open(f"{a.root}/meta.jsonl"):
    r = json.loads(l)
    metas[str(r.get("goodsNo", r.get("id")))] = r
done = set()
if os.path.exists(f"{a.root}/labels.jsonl"):
    done = {json.loads(l)["path"] for l in open(f"{a.root}/labels.jsonl")}
lf = open(f"{a.root}/labels.jsonl", "a")
dirs = sorted(glob.glob(f"{a.root}/img/*"))
for n, d in enumerate(dirs):
    for p in sorted(glob.glob(f"{d}/*.jpg")):
        if p in done:
            continue
        try:
            m_ = metas.get(os.path.basename(d), {})
            r = classify(p, m_.get("cat") or ("dress_skirt" if "đầm" in (m_.get("title") or "").lower() or "váy" in (m_.get("title") or "").lower()
                                               else "lower" if "quần" in (m_.get("title") or "").lower() else "upper"))
        except Exception as e:
            r = dict(type="error", err=str(e)[:100])
        lf.write(json.dumps(dict(path=p, id=os.path.basename(d), **r)) + "\n")
    if n % 500 == 0:
        lf.flush(); print(f"{n}/{len(dirs)}", flush=True)
lf.close()

# ghép cặp
by = {}
for l in open(f"{a.root}/labels.jsonl"):
    r = json.loads(l); by.setdefault(r["id"], []).append(r)
stats = {}
with open(f"{a.root}/pairs.jsonl", "w") as f:
    for pid, L in by.items():
        flats = [r for r in L if r["type"] == "flat"]
        worns = [r for r in L if r["type"] == "worn"]
        m = metas.get(pid, {})
        key = (m.get("cat") or m.get("product_type") or "?", m.get("gf") or m.get("gender") or "?")
        stats.setdefault(key, [0, 0, 0])[0] += 1
        if not flats or not worns:
            continue
        stats[key][1] += 1
        for w_ in worns:
            best = min(flats, key=lambda fl: np.linalg.norm(np.array(fl["color"]) - np.array(w_["color"])))
            dist = float(np.linalg.norm(np.array(best["color"]) - np.array(w_["color"])))
            if dist > a.max_color:
                continue
            stats[key][2] += 1
            f.write(json.dumps(dict(id=pid, cloth=best["path"], person=w_["path"], color_dist=round(dist, 1),
                                    person_box=w_["box"], cat=key[0], gender=key[1], name=m.get("name") or m.get("title"),
                                    brand=m.get("brandName") or m.get("vendor")), ensure_ascii=False) + "\n")
print("(loại, giới): [số sản phẩm, có cả flat+worn, số cặp]")
for k, v in sorted(stats.items(), key=lambda x: -x[1][0]):
    print(k, v)
