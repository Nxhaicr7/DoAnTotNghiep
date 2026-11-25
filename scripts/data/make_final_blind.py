"""Ghép bộ CHẤM MÙ CUỐI (PROJECT_STATUS mục 39): sản phẩm chưa train (results/final_blind/reserved_products.jsonl) + đầm Tstars
(ảnh trải phẳng/treo) ↔ ảnh người đời thường Tstars KHÔNG thuộc wild150. Chọn hoàn toàn bằng luật tự động, chốt TRƯỚC khi sinh ảnh.

Luật chọn ảnh người (đúng phạm vi đã chốt, mục 35–36):
  - cùng giới tính với sản phẩm; Tstars Pose ≠ ComplexPose; quay mặt trước (Keypoint R-CNN, vai trái nằm bên phải ảnh);
  - quần/chân váy/short/đầm: "đứng" như mục 35 = thấy hông, gối, cổ chân cả 2 bên, góc gối > 150°, đùi lệch phương đứng < 25°;
  - chân váy/short: ống chân KHÔNG bị vải che (< 30% vùng ống chân DensePose mang nhãn quần/váy/đầm/áo khoác/tất của SCHP) — thử đồ
    ngắn lên người mặc quần dài là giới hạn đã ghi ở mục 36, không thuộc phạm vi. (Không dùng nhãn "da chân" như body_coverage.py:
    SCHP gán jean/legging bó là da chân → lọt người mặc quần dài.);
  - bỏ trẻ em/thiếu niên (Tstars Age = Child/Teenager) — web bán đồ người lớn;
  - mỗi ảnh người dùng một lần; không ghép đồ với chính ảnh người của nó.
Chạy: ~/vton_bench/.venv_cat/bin/python scripts/data/make_final_blind.py   → results/final_blind/final_pairs.jsonl
"""
import glob, json, math, os, random

import torch
import torchvision
from PIL import Image

OUT = "results/final_blind"
SEED = 2026
N_DRESS_TSTARS = 30
DROP = {"3185359": "nhiều món trong 1 ảnh", "3476164": "chụp mặt sau", "3725048": "trùng sản phẩm 6138061 (2 shop)"}
KIND = {"pants": ("pants", "maxi"), "shorts": ("pants", "mini"), "skirt": ("skirt", None)}

wild = {json.loads(l)["id"].removeprefix("tstars_") for l in open("compare_data/wild/wild.jsonl")}
metas = {}
for f in sorted(glob.glob("eval_sets/Tstars/meta_s*.jsonl")):
    for l in open(f):
        m = json.loads(l)
        metas[m["id"]] = dict(m, mi=json.loads(m["model_info"]), ci=json.loads(m["cloth_info"]))

# --- ảnh người ứng viên + tư thế (Keypoint R-CNN, lưu cache) ---
persons = {i: f"eval_sets/Tstars/{m['category']}/{i}_model.jpg" for i, m in metas.items()
           if i not in wild and m["mi"]["Pose"] != "ComplexPose" and m["mi"]["Age"] not in ("Child", "Teenager")
           and os.path.exists(f"eval_sets/Tstars/{m['category']}/{i}_model.jpg")}
gender = {i: "M" if metas[i]["mi"]["Gender"] == "Male" else "F" for i in persons}
# Tstars thiếu phụ nữ đứng thẳng lộ ống chân → DỰ PHÒNG: ảnh người mặc của shop (sản phẩm KHÔNG train, KHÔNG thuộc bộ giữ riêng),
# ảnh sản phẩm chân váy/short/áo (ảnh áo toàn thân thường mặc kèm váy/short; luật lộ ống chân vẫn áp); chỉ dùng khi hết Tstars.
trained = {json.loads(l)["key"].rsplit("_", 2)[0] for l in open("train_data/deco512/index_train.jsonl")}
reserved = {f"{json.loads(l)['source']}_{json.loads(l)['id']}" for l in open(f"{OUT}/reserved_products.jsonl")}
for l in open("data/pairs_final_all.jsonl"):
    r = json.loads(l); k = f"{r['source']}_{r['id']}"
    if (r.get("sub") in ("skirt", "shorts") or r["norm_cat"] == "upper") and r["gender"] in ("F", "M") and k not in trained | reserved and f"shop_{k}" not in persons:
        persons[f"shop_{k}"] = r["person"]; gender[f"shop_{k}"] = r["gender"]
pose_f = f"{OUT}/person_pose.json"
pose = json.load(open(pose_f)) if os.path.exists(pose_f) else {}
todo = [i for i in persons if i not in pose]
if todo:
    w = torchvision.models.detection.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
    det = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=w).eval().cuda()
    for i in todo:
        im = Image.open(persons[i]).convert("RGB"); im.thumbnail((768, 768))
        with torch.no_grad():
            o = det([w.transforms()(im).cuda()])[0]
        if not len(o["scores"]) or o["scores"][0] < 0.9:
            pose[i] = None; continue
        k = max(range(len(o["scores"])), key=lambda j: float((o["boxes"][j][3] - o["boxes"][j][1]) * (o["scores"][j] > 0.9)))
        pose[i] = dict(kp=o["keypoints"][k][:, :2].round().tolist(), vis=(o["keypoints_scores"][k] > 1.0).tolist())
    json.dump(pose, open(pose_f, "w"))

# --- ống chân bị vải che? (SCHP nhãn đồ trên vùng ống chân DensePose 11–14, lưu cache) ---
legs_f = f"{OUT}/person_shin_cloth.json"
legs = json.load(open(legs_f)) if os.path.exists(legs_f) else {}
todo = [i for i in persons if i not in legs]
if todo:
    import sys
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../ai-services/tryon-service"))
    from tryon import BENCH
    from thirdparty.cloth_masker import AutoMasker
    masker = AutoMasker(densepose_ckpt=f"{BENCH}/cat_ckpt/DensePose", schp_ckpt=f"{BENCH}/cat_ckpt/SCHP", device="cuda")
    for i in todo:
        try:
            r = masker.preprocess_image(Image.open(persons[i]).convert("RGB"))
        except Exception:
            legs[i] = None; continue
        lip, atr = np.asarray(r["schp_lip"]), np.asarray(r["schp_atr"])
        dp = np.asarray(r["densepose"].resize(r["schp_lip"].size, Image.NEAREST))
        shin = np.isin(dp, [11, 12, 13, 14])
        cloth = np.isin(lip, [5, 6, 7, 8, 9, 10, 12]) | np.isin(atr, [4, 5, 6, 7])  # áo/đầm/khoác/tất/quần/jumpsuit/váy
        legs[i] = round(float(cloth[shin].mean()), 3) if shin.sum() > 200 else None
    json.dump(legs, open(legs_f, "w"))


def angle(a, b, c):
    v1, v2 = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
    return math.degrees(math.acos(max(-1, min(1, (v1[0] * v2[0] + v1[1] * v2[1]) / (math.hypot(*v1) * math.hypot(*v2) + 1e-6)))))


def front(p):
    kp, vis = p["kp"], p["vis"]
    return bool(vis[5] and vis[6] and kp[5][0] > kp[6][0]) or bool(vis[11] and vis[12] and kp[11][0] > kp[12][0])


def standing(p):
    kp, vis = p["kp"], p["vis"]
    if not all(vis[j] for j in (11, 12, 13, 14, 15, 16)):
        return False
    for h, k, a in ((11, 13, 15), (12, 14, 16)):
        thigh = math.degrees(math.atan2(abs(kp[k][0] - kp[h][0]), kp[k][1] - kp[h][1] + 1e-6))
        if angle(kp[h], kp[k], kp[a]) <= 150 or kp[k][1] <= kp[h][1] or thigh >= 25:
            return False
    return True


info = {}
for i, p in persons.items():
    po = pose.get(i)
    if not po or not front(po):
        continue
    info[i] = dict(gender=gender[i], upper_ok=all(po["vis"][j] for j in (5, 6, 11, 12)),
                   standing=standing(po), bare_shin=legs.get(i) is not None and legs[i] < 0.3)

# --- danh sách đồ: sản phẩm giữ riêng (bỏ ảnh lỗi) + đầm Tstars trải phẳng/treo ngoài wild150 ---
items = []
for l in open(f"{OUT}/reserved_products.jsonl"):
    r = json.loads(l)
    if r["id"] in DROP:
        continue
    kind, hem = KIND.get(r["sub"], ("dress", None) if r["cat"] == "dress" else (None, None))
    items.append(dict(id=f"{r['source']}_{r['id']}", source=r["source"], cloth=r["cloth"], category=r["cat"], sub=r["sub"] or r["cat"],
                      kind=kind, hem=hem, gender=r["gender"], name=r["name"]))
rng = random.Random(SEED)
dress = sorted(i for i, m in metas.items() if m["category"] == "dress" and i not in wild and m["ci"]["Clothing-Display_format"] in ("FlatLay", "Hanging")
               and os.path.exists(f"eval_sets/Tstars/dress/{i}_cloth.jpg"))
for i in rng.sample(dress, N_DRESS_TSTARS):
    items.append(dict(id=f"tstars_{i}", source="tstars", cloth=f"eval_sets/Tstars/dress/{i}_cloth.jpg", category="dress", sub="dress",
                      kind="dress", hem=None, gender="F", name=metas[i]["ci"]["Clothing-Style"]))

# --- ghép người: loại khó tìm người trước ---
NEED = {"shorts": lambda x: x["standing"] and x["bare_shin"], "skirt": lambda x: x["standing"] and x["bare_shin"],
        "pants": lambda x: x["standing"], "dress": lambda x: x["standing"], "upper": lambda x: x["upper_ok"]}
ORDER = ["shorts", "skirt", "pants", "dress", "upper"]
used, short = set(), []
items.sort(key=lambda it: (ORDER.index(it["sub"]), it["gender"] == "F", it["id"]))
for it in items:
    ok = [i for i, x in sorted(info.items()) if i not in used and x["gender"] == it["gender"] and NEED[it["sub"]](x)
          and f"tstars_{i}" != it["id"]]
    ok = [i for i in ok if not i.startswith("shop_")] or ok  # Tstars trước, hết mới dùng ảnh shop
    if not ok:
        short.append(it); continue
    i = rng.choice(ok); used.add(i)
    shop = i.startswith("shop_")
    it.update(person=persons[i], person_id=i if shop else f"tstars_{i}", person_source="shop" if shop else "tstars")
done = [it for it in items if "person" in it]
with open(f"{OUT}/final_pairs.jsonl", "w") as f:
    for it in done:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
import collections
print("người hợp lệ:", collections.Counter((x["gender"], x["standing"], x["bare_shin"]) for x in info.values()))
print("đã ghép:", len(done), collections.Counter((it["sub"], it["gender"]) for it in done))
print("THIẾU người:", collections.Counter((it["sub"], it["gender"]) for it in short))
