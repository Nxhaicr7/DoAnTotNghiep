"""Tải MỘT PHẦN glanceai/VTON-Synthetic-Pairs (CC BY 4.0, mở, không cần duyệt) và bung ra đúng bố cục VITON-HD.

Mỗi file parquet (~0,5 GB) chứa ~900–2.000 cặp: cloth / image / agnostic-mask / image-densepose, 768×1024.
Bung ra: <out>/<subset>/<split>/{image,cloth,agnostic-mask,image-densepose}/ + <split>_pairs.txt
và <out>/<subset>/<split>_tagged.json (caption giống vitonhd_*_tagged.json mà IDM-VTON đang dùng).
Ảnh là ảnh SINH bằng Flux — chỉ dùng làm một phần dữ liệu. Ghi nguồn: Duff et al., Glance InMobi.

    ../../.venv/bin/python get_glance.py                       # mặc định: quần 3 shard train/subset, áo 1 shard
    ../../.venv/bin/python get_glance.py --subsets mens-lowerwear --train-shards 1 --test-shards 0
"""
import argparse
import json
import os
import urllib.request

import pyarrow.parquet as pq

REPO = "https://huggingface.co/datasets/glanceai/VTON-Synthetic-Pairs"
COLS = {"image": "image", "cloth": "cloth", "agnostic-mask": "agnostic-mask", "image-densepose": "image-densepose"}
DEFAULT_SHARDS = {"mens-lowerwear": 3, "womens-lowerwear": 3, "mens-upperwear": 1, "womens-upperwear": 1}


def list_files(subset, split):
    url = f"https://huggingface.co/api/datasets/glanceai/VTON-Synthetic-Pairs/tree/main/{subset}/{split}"
    with urllib.request.urlopen(url, timeout=60) as r:
        return sorted(x["path"] for x in json.load(r) if x["path"].endswith(".parquet"))


def download(path, dst):
    if os.path.exists(dst):
        return
    urllib.request.urlretrieve(f"{REPO}/resolve/main/{path}", dst + ".part")
    os.replace(dst + ".part", dst)


def unpack(parquet_path, out_dir):
    names = []
    pf = pq.ParquetFile(parquet_path)
    for g in range(pf.num_row_groups):  # đọc từng nhóm hàng cho đỡ tốn RAM
        for row in pf.read_row_group(g).to_pylist():
            for col, folder in COLS.items():
                os.makedirs(os.path.join(out_dir, folder), exist_ok=True)
                with open(os.path.join(out_dir, folder, row[col]["path"]), "wb") as f:
                    f.write(row[col]["bytes"])
            names.append(row["image"]["path"])
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../../Glance")
    ap.add_argument("--subsets", nargs="+", default=list(DEFAULT_SHARDS))
    ap.add_argument("--train-shards", type=int, help="số shard train mỗi subset (mặc định theo DEFAULT_SHARDS)")
    ap.add_argument("--test-shards", type=int, default=1)
    args = ap.parse_args()

    for subset in args.subsets:
        n_train = args.train_shards if args.train_shards is not None else DEFAULT_SHARDS[subset]
        for split, n in [("train", n_train), ("test", args.test_shards)]:
            if n <= 0:
                continue
            out_dir = os.path.join(args.out, subset, split)
            cache = os.path.join(args.out, "_parquet")
            os.makedirs(cache, exist_ok=True)
            names = []
            for path in list_files(subset, split)[:n]:
                local = os.path.join(cache, path.replace("/", "__"))
                print(f"[{subset}/{split}] tải {path}", flush=True)
                download(path, local)
                names += unpack(local, out_dir)
            with open(os.path.join(args.out, subset, f"{split}_pairs.txt"), "w") as f:
                f.writelines(f"{x} {x}\n" for x in names)  # paired: ảnh người và ảnh đồ cùng tên
            tagged = os.path.join(args.out, subset, f"{split}_tagged.json")
            download(f"{subset}/{split}_tagged.json", tagged)
            print(f"[{subset}/{split}] {len(names)} cặp -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
