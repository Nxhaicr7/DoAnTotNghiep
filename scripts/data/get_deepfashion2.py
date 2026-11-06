"""Lấy cặp (ảnh món đồ, ảnh người mặc đúng món đó) từ DeepFashion2 — bản sao không mật khẩu sahirp/deepfashion2.

Trường dữ liệu DeepFashion2 (README gốc): source = shop | user; ảnh cùng pair_id là cùng một sản phẩm; trong một
pair_id, item cùng style (>0) là cùng một món; viewpoint 1 = không có người mặc, 2 = chính diện, 3 = nghiêng/sau;
occlusion 1 = ít/không che, 2 = vừa, 3 = nhiều; zoom_in 1 = không zoom; scale 1 = nhỏ, 2 = vừa, 3 = lớn.

Cặp hợp lệ:
  - ảnh món đồ: item có viewpoint 1 (không người mặc) — đa số do NGƯỜI DÙNG tự chụp (treo/trải), ít ảnh của shop;
    ưu tiên ảnh shop, rồi ảnh có ít món nhất;
  - ảnh người: cùng pair_id, cùng style, cùng category, viewpoint 2 (chính diện), occlusion ≤ 2, zoom_in 1, scale ≥ 2
    (KHÔNG lấy ảnh quay lưng làm cặp: dễ dạy model vẽ mặt trước lên lưng).
Bước: 1) tải annos (~0,2 GB)  2) lọc cặp → pairs_<split>.jsonl  3) chỉ tải ảnh có trong cặp.
Giấy phép gốc: phi thương mại, nghiên cứu — ghi nguồn Ge et al., CVPR 2019.

    python3 get_deepfashion2.py                 # cả 3 bước
    python3 get_deepfashion2.py --stage pairs   # chỉ lọc lại cặp (annos đã có)
"""
import argparse
import collections
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from get_zip_subset import fetch_chunk, make_chunks
from remote_zip import open_remote_zip

BASE = "https://huggingface.co/datasets/sahirp/deepfashion2/resolve/main/"
SPLITS = ["train", "validation"]
GROUP = {**{c: "upper" for c in range(1, 7)}, **{c: "lower" for c in (7, 8, 9)},
         **{c: "dress" for c in range(10, 14)}}


def download(z, members, out, workers):
    todo = [m for m in members
            if not (os.path.exists(os.path.join(out, m.filename))
                    and os.path.getsize(os.path.join(out, m.filename)) == m.file_size)]
    print(f"  còn thiếu {len(todo)}/{len(members)} file ({sum(m.compress_size for m in todo) / 1e9:.2f} GB)", flush=True)
    chunks, done = make_chunks(todo), 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch_chunk, z.fp, c, out) for c in chunks]
        for k, fu in enumerate(as_completed(futs), 1):
            done += fu.result()
            if k % 20 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} khúc, {done / 1e9:.2f} GB", flush=True)


def build_pairs(root, split):
    ann_dir = os.path.join(root, split, "annos")
    garments, persons = collections.defaultdict(list), collections.defaultdict(list)
    for fn in os.listdir(ann_dir):
        a = json.load(open(os.path.join(ann_dir, fn)))
        img = fn.replace(".json", ".jpg")
        items = [v for k, v in a.items() if k.startswith("item")]
        for it in items:
            if it["style"] <= 0:
                continue
            key = (a["pair_id"], it["style"], it["category_id"])
            rec = {"img": img, "source": a["source"], "bbox": it["bounding_box"], "n_items": len(items)}
            if it["viewpoint"] == 1:
                garments[key].append(rec)
            elif it["viewpoint"] == 2 and it["occlusion"] <= 2 and it["zoom_in"] == 1 and it["scale"] >= 2:
                persons[key].append(rec)
    pairs = []
    for key, ps in persons.items():
        gs = garments.get(key)
        if not gs:
            continue
        g = min(gs, key=lambda r: (r["source"] != "shop", r["n_items"]))
        for p in ps:
            pairs.append({"split": split, "category": GROUP[key[2]], "df2_category_id": key[2],
                          "pair_id": key[0], "style": key[1],
                          "person": p["img"], "person_source": p["source"], "person_bbox": p["bbox"],
                          "garment": g["img"], "garment_source": g["source"], "garment_bbox": g["bbox"],
                          "garment_n_items": g["n_items"]})
    with open(os.path.join(root, f"pairs_{split}.jsonl"), "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in pairs)
    c = collections.Counter((p["category"], p["person_source"]) for p in pairs)
    prods = collections.Counter(p["category"] for p in {(p["pair_id"], p["style"], p["category"]): p
                                                         for p in pairs}.values())
    print(f"[{split}] {len(pairs)} cặp; theo (loại, nguồn ảnh người): {dict(c)}; số món khác nhau: {dict(prods)}")
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../../DeepFashion2")
    ap.add_argument("--stage", choices=["all", "annos", "pairs", "images"], default="all")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    for split in SPLITS:
        z = open_remote_zip([BASE + f"{split}.zip"])
        if args.stage in ("all", "annos"):
            print(f"[{split}] tải annos", flush=True)
            download(z, [m for m in z.infolist() if "/annos/" in m.filename and not m.is_dir()], args.out, args.workers)
        if args.stage in ("all", "pairs"):
            build_pairs(args.out, split)
        if args.stage in ("all", "images"):
            with open(os.path.join(args.out, f"pairs_{split}.jsonl")) as f:
                need = {f"{split}/image/{x}" for p in map(json.loads, f) for x in (p["person"], p["garment"])}
            print(f"[{split}] tải {len(need)} ảnh", flush=True)
            download(z, [m for m in z.infolist() if m.filename in need], args.out, args.workers)


if __name__ == "__main__":
    main()
