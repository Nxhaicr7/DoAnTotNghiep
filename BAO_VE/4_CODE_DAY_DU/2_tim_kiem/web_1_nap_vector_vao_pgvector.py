"""Nạp một lần vào ai_database từ data/search_index.pt (vector ảnh) và ../chatbot-service/data/products.jsonl (meta).

Chạy lại được: sản phẩm đã có thì cập nhật (ON CONFLICT DO UPDATE). Bỏ qua sản phẩm có vector nhưng không có trong jsonl.
    python seed_db.py [đường_dẫn_search_index.pt]
"""
import json
import os
import sys
from collections import defaultdict

import torch

import ai_store

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "search_index.pt")
PRODUCTS = os.path.join(HERE, "..", "chatbot-service", "data", "products.jsonl")
# products.jsonl ghi đường dẫn tương đối, catalog ghi URL đầy đủ. Phải nạp đúng URL của catalog, nếu không event đầu tiên của mỗi
# sản phẩm (kể cả chỉ đổi giá) bị coi là đổi ảnh và embed lại.
MEDIA_PREFIX = os.environ.get("SEED_MEDIA_PREFIX", "http://localhost:9000/fashion-media/ai-products/")
DATABASE_URL = os.environ.get("AI_DATABASE_URL", "postgresql://root:root@localhost:5440/ai_database")

index = torch.load(INDEX)
if index["vecs"].shape[1] != ai_store.DIMENSION:
    raise SystemExit(f"Index có {index['vecs'].shape[1]} chiều, schema cần {ai_store.DIMENSION} (sửa ai_store.DIMENSION)")
products = {p["id"]: p for p in map(json.loads, open(PRODUCTS, encoding="utf-8"))}
rows_of = defaultdict(list)
for row, product_id in enumerate(index["ids"]):
    rows_of[product_id].append(row)

connection = ai_store.connect(DATABASE_URL)
skipped = 0
for product_id, rows in rows_of.items():
    product = products.get(product_id)
    if product is None:
        skipped += 1
        continue
    image_urls = [MEDIA_PREFIX + path for path in product["images"].get("product", []) + product["images"].get("model", [])]
    row = ai_store.product_row(product["product_type"], product["gender"], product["name_vi"] or product["name"], product["brand"],
                               product["price_vnd"], product["colors"] or [], image_urls)
    ai_store.upsert_product(connection, product_id, row, index["vecs"][rows].float().tolist(), index["model_version"])
print(f"đã nạp {len(rows_of) - skipped} sản phẩm, bỏ qua {skipped} (không có trong products.jsonl)")
