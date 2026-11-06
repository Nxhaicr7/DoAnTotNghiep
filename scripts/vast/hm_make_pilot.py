"""Tạo tập pilot H&M cho SigLIP2 retrieval: T-shirt + Trousers, ~4.000 ảnh mỗi loại.

- Chỉ lấy sản phẩm có ảnh và có detail_desc.
- Chia train/val/test = 80/10/10 THEO product_code (cùng một mẫu, khác màu -> cùng split),
  để không rò rỉ dữ liệu giữa train và test khi fine-tune sau này.
- Text truy vấn = "<màu> <tên sản phẩm>. <mô tả>" vì nhiều sản phẩm chỉ khác màu, mô tả trùng nhau.
Chỉ dùng thư viện chuẩn của Python.
"""
import argparse
import collections
import csv
import os
import random
import zipfile

p = argparse.ArgumentParser()
p.add_argument("--zip", default="/workspace/hm/h-and-m-personalized-fashion-recommendations.zip")
p.add_argument("--articles", default="/workspace/hm/articles.csv")
p.add_argument("--out", default="/workspace/hm/pilot")
p.add_argument("--categories", nargs="+", default=["T-shirt", "Trousers"])
p.add_argument("--per_category", type=int, default=4000)
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

archive = zipfile.ZipFile(args.zip)
in_zip = set(archive.namelist())

def image_path(article_id):
    return f"images/{article_id[:3]}/{article_id}.jpg"

by_code = collections.defaultdict(list)
for r in csv.DictReader(open(args.articles)):
    if (r["product_type_name"] in args.categories and r["detail_desc"].strip()
            and image_path(r["article_id"]) in in_zip):
        by_code[(r["product_type_name"], r["product_code"])].append(r)

rng = random.Random(args.seed)
selected = []
for cat in args.categories:
    codes = sorted(code for c, code in by_code if c == cat)
    rng.shuffle(codes)
    chosen, count = [], 0
    for code in codes:
        if count >= args.per_category:
            break
        chosen.append(code)
        count += len(by_code[(cat, code)])
    n = len(chosen)
    split_of = {code: "train" if i < 0.8 * n else "val" if i < 0.9 * n else "test"
                for i, code in enumerate(chosen)}
    for code in chosen:
        for r in by_code[(cat, code)]:
            selected.append((r, split_of[code]))

os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
with open(os.path.join(args.out, "pilot.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["article_id", "category", "product_code", "split", "text"])
    for r, split in selected:
        text = f'{r["colour_group_name"]} {r["prod_name"]}. {r["detail_desc"].strip()}'
        writer.writerow([r["article_id"], r["product_type_name"], r["product_code"], split, text])
        with open(os.path.join(args.out, "images", r["article_id"] + ".jpg"), "wb") as img:
            img.write(archive.read(image_path(r["article_id"])))

print(collections.Counter((r["product_type_name"], s) for r, s in selected))
print("total:", len(selected))
