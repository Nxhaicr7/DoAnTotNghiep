"""Dựng file index cho search-service từ vector ảnh catalog đã tính sẵn.

Chạy ở thư mục gốc repo:
  python scripts/build_search_index.py [--out ai-services/search-service/data/search_index.pt]
Đầu vào: pairs_final_all.jsonl (ảnh sản phẩm của từng id), vector ảnh catalog (siglip2-so400m, cùng thứ tự dòng với pairs) và
train_data/products.jsonl (loại, giới tính, tên, thương hiệu). Phần ảnh của model không đổi khi fine-tune nên dùng được vector này.
"""
import argparse
import json
import os

import torch

VERSION = "siglip2-so400m-bilingual-v1"  # phải trùng VERSION trong ai-services/search-service/app.py

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default="data/pairs_final_all.jsonl")
ap.add_argument("--vecs", default="train_data/siglip/catalog_siglip2-so400m-patch14-384.pt")
ap.add_argument("--products", default="train_data/products.jsonl")
ap.add_argument("--out", default="train_data/siglip/search_index.pt")
a = ap.parse_args()

rows, vecs = [json.loads(l) for l in open(a.pairs)], torch.load(a.vecs)
prods = {p["id"]: p for p in map(json.loads, open(a.products))}
seen, keep = set(), []
for i, r in enumerate(rows):  # một sản phẩm có nhiều dòng (khác ảnh người mẫu), mỗi ảnh sản phẩm chỉ giữ một lần
    if r["id"] in prods and (r["id"], r["cloth"]) not in seen:  # sp bị ẩn khỏi web không có trong products.jsonl
        seen.add((r["id"], r["cloth"]))
        keep.append(i)
meta = {}
for i in keep:
    p = prods[rows[i]["id"]]
    meta.setdefault(p["id"], dict(category=p["category"], product_type=p["product_type"], gender=p["gender"],
                                  name=p["name"], brand=p["brand"]))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
torch.save(dict(model_version=VERSION, ids=[rows[i]["id"] for i in keep], vecs=vecs[keep].half(), meta=meta), a.out)
print(f"{a.out}: {len(meta)} sản phẩm, {len(keep)} ảnh")
