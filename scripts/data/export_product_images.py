"""Gói ẢNH SẢN PHẨM của web để bàn giao (thư mục ảnh crawl bị gitignore): chỉ lấy các file mà train_data/products.jsonl trỏ tới
(images.product + images.model), giữ nguyên đường dẫn tương đối → giải nén ở thư mục gốc repo là đường dẫn trong products.jsonl dùng
được ngay.
  python scripts/data/export_product_images.py [--out product_images.zip]
"""
import argparse
import json
import os
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="product_images.zip")
    a = ap.parse_args()
    paths = sorted({f for p in map(json.loads, open("train_data/products.jsonl")) for k in ("product", "model") for f in p["images"][k]})
    missing = [f for f in paths if not os.path.exists(f)]
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_STORED) as z:  # ảnh jpg đã nén sẵn
        for f in paths:
            if os.path.exists(f):
                z.write(f)
    print(f"{len(paths) - len(missing)} ảnh → {a.out} ({os.path.getsize(a.out) / 2**20:.0f} MB); thiếu {len(missing)}")


if __name__ == "__main__":
    main()
