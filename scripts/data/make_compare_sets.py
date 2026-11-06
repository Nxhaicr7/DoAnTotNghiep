"""Dựng dữ liệu cho thí nghiệm SO SÁNH 3 MODEL (IDM-VTON / CatVTON-mix / FastFit-SR) — cổng quyết định mục 5.3.

1) dc/   : DressCode test PAIRED (có ảnh đáp án → SSIM/LPIPS/FID/KID), N cặp mỗi loại, cùng một danh sách cho cả
           3 model nhưng mỗi model đọc đúng định dạng + tiền xử lý chính thức của tác giả:
             dc/idm/<loại>/      images, skeletons, label_maps, keypoints, image-densepose, dc_caption.txt (IDM-VTON)
             dc/catvton/<loại>/  images, agnostic_masks (mask của DressCode-Test)                    (CatVTON)
             dc/fastfit/         person, cloth, mask, dwpose (= DressCode-Test)                       (FastFit)
             dc/gt/              ảnh người gốc để tính metric;  dc/pairs.txt: <người> <đồ> <loại>
2) wild/ : ảnh ĐỜI THƯỜNG không có đáp án (Tstars + VTONQA) → mỗi model tự tạo mask bằng pipeline demo của tác giả
           (giống web thật), dùng để chấm mù. wild/wild.jsonl: id, person, cloth, category (upper|lower|dress), caption.
Tất cả là symlink → đẩy lên máy GPU bằng rsync -L (chép nội dung thật).

    python3 make_compare_sets.py            # mặc định 150 cặp DC/loại; wild: Tstars 100/loại + VTONQA 50/loại
"""
import argparse
import json
import os
import random

from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DC, DCT = f"{ROOT}/DressCode", f"{ROOT}/eval_sets/DressCode-Test/DressCode-Test"
TSTARS, VTONQA = f"{ROOT}/eval_sets/Tstars", f"{ROOT}/eval_sets/VTONQA/dataset"
CATS = {"upper": "upper_body", "lower": "lower_body", "dresses": "dresses"}  # tên trong DressCode-Test → thư mục DressCode


def link(src, dst):
    assert os.path.exists(src), src
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.lexists(dst):
        os.symlink(src, dst)


def build_dc(out, n):
    lines = [l.split() for l in open(f"{DCT}/test_pairs_unpaired.txt") if l.strip()]
    chosen = []
    for short, cat in CATS.items():
        rows = [r for r in lines if r[2] == short]
        step = len(rows) / n
        chosen += [(rows[int(i * step)][0], cat, short) for i in range(n)]  # rải đều trên cả tập test
    captions = {cat: dict(l.rstrip("\n").split(" ", 1) for l in open(f"{DC}/{cat}/dc_caption.txt"))
                for cat in CATS.values()}
    pairs = {cat: [] for cat in CATS.values()}
    for person, cat, short in chosen:
        cloth = person.replace("_0.jpg", "_1.jpg")  # paired: đúng món người đang mặc
        stem = person[:-len("_0.jpg")]
        pairs[cat].append((person, cloth, short))
        link(f"{DC}/{cat}/images/{person}", f"{out}/dc/gt/{person}")
        for sub, name in [("images", person), ("images", cloth), ("skeletons", f"{stem}_5.jpg"),
                          ("label_maps", f"{stem}_4.png"), ("keypoints", f"{stem}_2.json"),
                          ("image-densepose", person)]:
            link(f"{DC}/{cat}/{sub}/{name}", f"{out}/dc/idm/{cat}/{sub}/{name}")
        for name in (person, cloth):
            link(f"{DC}/{cat}/images/{name}", f"{out}/dc/catvton/{cat}/images/{name}")
        link(f"{DCT}/mask/{stem}_0.png", f"{out}/dc/catvton/{cat}/agnostic_masks/{stem}_0.png")
        link(f"{DCT}/person/{person}", f"{out}/dc/fastfit/person/{person}")
        link(f"{DCT}/cloth/{cloth}", f"{out}/dc/fastfit/cloth/{cloth}")
        link(f"{DCT}/mask/{stem}_0.png", f"{out}/dc/fastfit/mask/{stem}_0.png")
        link(f"{DCT}/dwpose/{stem}_0.png", f"{out}/dc/fastfit/dwpose/{stem}_0.png")
    for cat, ps in pairs.items():
        for tool in ("idm", "catvton"):
            with open(f"{out}/dc/{tool}/{cat}/test_pairs_paired.txt", "w") as f:
                f.writelines(f"{p} {c}\n" for p, c, _ in ps)
        with open(f"{out}/dc/idm/{cat}/dc_caption.txt", "w") as f:
            f.writelines(f"{c} {captions[cat][c]}\n" for _, c, _ in ps if c in captions[cat])
    all_pairs = [x for ps in pairs.values() for x in ps]
    with open(f"{out}/dc/fastfit/test_pairs_unpaired.txt", "w") as f:  # FastFit đọc file này kể cả khi --paired
        f.writelines(f"{p} {c} {s}\n" for p, c, s in all_pairs)
    with open(f"{out}/dc/pairs.txt", "w") as f:
        f.writelines(f"{p} {c} {CATS[s]}\n" for p, c, s in all_pairs)
    print(f"dc: {len(all_pairs)} cặp ({n}/loại)")


def tstars_caption(info):
    d = json.loads(info or "{}")
    return " ".join(x for x in (d.get("Clothing-Style"), d.get("Clothing-Category")) if x) or None


def build_wild(out, n_tstars, n_vtonqa, seed):
    rng = random.Random(seed)
    rows = [json.loads(l) for f in sorted(os.listdir(TSTARS)) if f.startswith("meta_s")
            for l in open(f"{TSTARS}/{f}")]
    rows = [r for r in rows if json.loads(r["model_info"]).get("Age") != "Child"]  # web bán đồ người lớn
    by = {k: [r for r in rows if r["category"] in v] for k, v in
          {"upper": ["up"], "lower": ["pant", "skirt"], "dress": ["dress"]}.items()}
    pants = [r for r in rows if r["category"] == "pant"]  # quần rất ít trong Tstars → lấy hết quần trước
    samples = []
    for cat, rs in by.items():
        pick = pants + rng.sample([r for r in rs if r["category"] != "pant"], n_tstars - len(pants)) \
            if cat == "lower" else rng.sample(rs, min(n_tstars, len(rs)))
        for r in pick:
            samples.append({"id": f"tstars_{r['id']}", "source": "tstars", "category": cat,
                            "person": f"{TSTARS}/{r['category']}/{r['id']}_model.jpg",
                            "cloth": f"{TSTARS}/{r['category']}/{r['id']}_cloth.jpg",
                            "caption": tstars_caption(r["cloth_info"]) or {"upper": "top", "lower": "bottoms",
                                                                           "dress": "dress"}[cat],
                            "model_info": r["model_info"]})
    vq = [l.split() for l in open(f"{VTONQA}/test_pairs_unpaired.txt") if l.strip()]
    # Cả 3 demo đều cắt giữa về 3:4 → ảnh quá dọc (< 0,7) bị mất tới 44% chiều cao (đầu/chân), ảnh quá nhỏ bị
    # phóng to nhiều: bỏ để kết quả phản ánh model chứ không phải lỗi khung hình.
    def usable(name):
        w, h = Image.open(f"{VTONQA}/image/{name}").size
        return w / h >= 0.7 and min(w, h) >= 512
    vq = [r for r in vq if usable(r[0])]
    for cat, key in [("upper", "upper"), ("lower", "lower"), ("dress", "whole")]:
        pool = [r for r in vq if r[0].endswith(f"_{key}.jpg")]
        for person, cloth in rng.sample(pool, min(n_vtonqa, len(pool))):
            samples.append({"id": f"vtonqa_{person[:-4]}_{cloth[:-4]}", "source": "vtonqa", "category": cat,
                            "person": f"{VTONQA}/image/{person}", "cloth": f"{VTONQA}/cloth/{cloth}",
                            "caption": {"upper": "top", "lower": "bottoms", "dress": "dress"}[cat]})
    with open(f"{out}/wild/wild.jsonl", "w") as f:
        for s in samples:
            ext = os.path.splitext(s["person"])[1]
            link(s["person"], f"{out}/wild/person/{s['id']}{ext}")
            link(s["cloth"], f"{out}/wild/cloth/{s['id']}{os.path.splitext(s['cloth'])[1]}")
            s["person"] = f"person/{s['id']}{ext}"
            s["cloth"] = f"cloth/{s['id']}{os.path.splitext(s['cloth'])[1]}"
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"wild: {len(samples)} mẫu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/compare_data")
    ap.add_argument("--n-dc", type=int, default=150)
    ap.add_argument("--n-tstars", type=int, default=100)
    ap.add_argument("--n-vtonqa", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(f"{args.out}/wild", exist_ok=True)
    build_dc(args.out, args.n_dc)
    build_wild(args.out, args.n_tstars, args.n_vtonqa, args.seed)


if __name__ == "__main__":
    main()
