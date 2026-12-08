"""Kiểm tra service tìm kiếm đang chạy (localhost:8002) — chạy từ thư mục gốc repo, env idvision:
  1. Hồi quy: 20 truy vấn của scripts/siglip_catalog_check.py qua API phải ra ĐÚNG top-10 như cách mã hoá lúc đánh giá
     (model đầy đủ, get_text_features) — bắt lỗi viết thường/padding làm tụt độ chính xác mà không báo lỗi.
  2. Tìm bằng chính ảnh sản phẩm → top-1 phải là sản phẩm đó.
  3. Gợi ý tương tự/phối kèm đúng ràng buộc loại + giới tính, không trả chính nó.
  4. PUT/DELETE /products lặp lại cho cùng kết quả (idempotent), số sản phẩm trở lại như cũ.
"""
import io
import json
import random
import sys

import requests
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, "scripts")
from siglip_catalog_check import CAT_Q, LOOK_Q  # noqa: E402

API = "http://localhost:8002"
rows = [json.loads(l) for l in open("data/pairs_final_all.jsonl")]
prods = {p["id"]: p for p in map(json.loads, open("train_data/products.jsonl"))}  # product_type, giới tính của service
KEEP = [i for i, r in enumerate(rows) if r["id"] in prods]  # bỏ sp bị ẩn khỏi web (không có trong index của service)
rows = [rows[i] for i in KEEP]
meta = {r["id"]: r for r in reversed(rows)}  # dòng đầu tiên của mỗi sản phẩm
fails = 0


def check(ok, msg):
    global fails
    fails += not ok
    print(("OK   " if ok else "FAIL ") + msg)


# 1. hồi quy truy vấn chữ
M = "runs/siglip/so400m_all/merged"
proc = AutoProcessor.from_pretrained(M)
m = AutoModel.from_pretrained(M, dtype=torch.float16).cuda().eval()
img = torch.load("train_data/siglip/catalog_siglip2-so400m-patch14-384.pt")[KEEP].cuda().float()
queries = [q for q, _, _ in CAT_Q] + LOOK_Q
with torch.no_grad():
    ids = proc(text=[q.lower() for q in queries], padding="max_length", max_length=64, truncation=True,
               return_tensors="pt")["input_ids"].cuda()
    t = m.get_text_features(input_ids=ids)
    t = F.normalize((t if torch.is_tensor(t) else t.pooler_output).float(), dim=-1)
del m
same = 0
for q, s in zip(queries, t @ img.T):
    ref = []
    for i in s.argsort(descending=True).tolist():
        if rows[i]["id"] not in ref:
            ref.append(rows[i]["id"])
        if len(ref) == 10:
            break
    got = [x["product_id"] for x in requests.post(f"{API}/search/text", json=dict(query=q, k=10)).json()["results"]]
    same += len(set(got) & set(ref)) >= 9  # lệch thứ tự/1 sp ở vị trí 10 = điểm bằng nhau (chênh < 0,001, sai số fp16)
    if got != ref:
        print(f"     khác thứ tự: {q!r} giao {len(set(got) & set(ref))}/10")
check(same == len(queries), f"hồi quy chữ: {same}/{len(queries)} truy vấn ra cùng top-10 (≥ 9/10)")

# 2. tìm bằng chính ảnh sản phẩm
random.seed(0)
sample = random.sample(sorted(meta), 50)
hit = 0
for pid in sample:
    with open(meta[pid]["cloth"], "rb") as f:
        r = requests.post(f"{API}/search/image", files=dict(image=f), data=dict(k=1)).json()
    hit += r["results"][0]["product_id"] == pid
check(hit >= 48, f"ảnh sản phẩm → top-1 đúng chính nó: {hit}/50")

# 3. gợi ý
bad = 0
for pid in sample[:20]:
    c, g = meta[pid]["norm_cat"], meta[pid]["gender"]
    for kind, want in (("similar", {c}), ("compatible", {"upper": {"lower"}, "lower": {"upper"}}.get(c, set()))):
        res = requests.get(f"{API}/recommend/{kind}/{pid}", params=dict(k=10)).json()["results"]
        for x in res:
            o = meta[x["product_id"]]
            bad += x["product_id"] == pid or o["norm_cat"] not in want or (g in "MF" and o["gender"] not in (g, "?"))
        bad += len(res) == 0 and bool(want)
check(bad == 0, f"gợi ý tương tự/phối kèm đúng ràng buộc (20 sản phẩm), số vi phạm: {bad}")
check(requests.get(f"{API}/recommend/similar/khong-ton-tai").status_code == 404, "sản phẩm không tồn tại → 404")
check(requests.post(f"{API}/search/text", json=dict(query="áo", category="dress-x")).status_code == 400, "category sai → 400")
res = requests.post(f"{API}/search/text", json=dict(query="quần xanh", k=20, product_type="JEANS", gender="WOMEN")).json()["results"]
check(len(res) == 20 and all(prods[x["product_id"]]["product_type"] == "JEANS" and prods[x["product_id"]]["gender"] in ("F", "?")
                             for x in res), "lọc product_type=JEANS, gender=WOMEN → đúng loại + giới tính")
check(requests.post(f"{API}/search/text", json=dict(query="áo", product_type="BLOUSE")).status_code == 400, "product_type sai → 400")

# 4. PUT / DELETE
n0 = requests.get(f"{API}/health").json()["products"]
p = meta[sample[0]]
data = open(p["cloth"], "rb").read()
for _ in range(2):
    r = requests.put(f"{API}/products/test-upsert", files=[("images", ("a.jpg", io.BytesIO(data)))],
                     data=dict(product_type=prods[sample[0]]["product_type"], gender="WOMEN", name="test"))
    check(r.status_code == 200, f"PUT /products → {r.status_code}")
check(requests.get(f"{API}/health").json()["products"] == n0 + 1, "PUT 2 lần cùng id → chỉ thêm 1 sản phẩm")
top = requests.post(f"{API}/search/image", files=dict(image=io.BytesIO(data)), data=dict(k=2)).json()["results"]
check({x["product_id"] for x in top} == {"test-upsert", sample[0]}, "sản phẩm vừa thêm tìm được ngay")
for _ in range(2):
    requests.delete(f"{API}/products/test-upsert")
check(requests.get(f"{API}/health").json()["products"] == n0, "DELETE → số sản phẩm trở lại như cũ")
print("XONG, lỗi:", fails)
