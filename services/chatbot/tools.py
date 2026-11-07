"""6 tool của chatbot (đúng danh sách đề cương 5.5) + dữ liệu chúng đọc.

Dữ liệu sản phẩm: train_data/products.jsonl (scripts/data/build_products.py). Tìm kiếm/phối kèm: gọi service tìm kiếm (SEARCH_URL).
Giỏ hàng: backend gửi kèm request (lấy từ phiên đã xác thực) — LLM KHÔNG truyền user_id, không có tool sửa giỏ hàng.
Mỗi tool trả (kết quả JSON cho LLM, tập product_id xuất hiện trong kết quả) → app.py chỉ cho phép hiển thị id trong tập này.
"""
import json
import os

import requests

from services.envload import load_env

load_env()  # module này đọc SEARCH_URL / CHAT_PRODUCTS lúc import → tự nạp .env, không phụ thuộc thứ tự import
ROOT = os.path.dirname(os.path.abspath(__file__))
PRODUCTS = os.environ.get("CHAT_PRODUCTS", "train_data/products.jsonl")
SEARCH_URL = os.environ.get("SEARCH_URL", "http://localhost:8002")
POLICY = json.load(open(os.path.join(ROOT, "data/policy.json")))
SIZE_GUIDE = json.load(open(os.path.join(ROOT, "data/size_guide.json")))
CATALOG = {p["id"]: p for p in map(json.loads, open(PRODUCTS))}
CAT_VI = {"upper": "áo", "lower": "quần/chân váy", "dress": "đầm", "other": "khác"}


def summary(p):
    """Thông tin rút gọn của 1 sản phẩm — mọi tool dùng chung, để LLM chỉ thấy dữ liệu thật."""
    return dict(product_id=p["id"], name=p["name_vi"] or p["name"], brand=p["brand"], category=p["category"],
                sub=p["sub"], gender=p["gender"], price_vnd=p["price_vnd"], colors=p["colors"],
                tryon_supported=p["tryon"]["supported"])


def keep(p, gender=None, min_price=None, max_price=None, tryon_only=False, sub=None):
    if gender and p["gender"] not in (gender, "?"):
        return False
    if min_price is not None and p["price_vnd"] < min_price:
        return False
    if max_price is not None and p["price_vnd"] > max_price:
        return False
    if sub and p["sub"] != sub:
        return False
    return not tryon_only or p["tryon"]["supported"]


def _search(path, **kw):
    r = requests.request("POST" if path.startswith("/search") else "GET", SEARCH_URL + path,
                         **({"json": kw} if path.startswith("/search") else {"params": kw}), timeout=30)
    r.raise_for_status()
    return [x["product_id"] for x in r.json()["results"]]


def search_products(query, category=None, sub=None, gender=None, min_price=None, max_price=None, tryon_only=False, limit=6):
    # k=10000: xếp hạng CẢ catalog rồi mới lọc giá/sub/tryon (k=100 cũ làm sót sp khi lọc giá chặt — s013, s014 bộ test)
    ids = _search("/search/text", query=query, k=10000, category=category, gender=gender)
    hits = [CATALOG[i] for i in ids if i in CATALOG and keep(CATALOG[i], gender, min_price, max_price, tryon_only, sub)]
    return [summary(p) for p in hits[:max(1, min(limit, 10))]]


def get_product_detail(product_id):
    p = CATALOG.get(product_id)
    if p is None:
        return {"error": f"không có sản phẩm {product_id}"}
    d = summary(p)
    d.update(sizes=p["sizes"], description=(p["description"] or "")[:800] or None, price_note=p["price_note"])
    return d


def get_cart_items(cart):
    items = []
    for it in cart or []:
        p = CATALOG.get(str(it.get("product_id")))
        if p:
            items.append(dict(summary(p), quantity=it.get("quantity", 1), size=it.get("size")))
    return {"items": items} if items else {"items": [], "note": "giỏ hàng trống"}


def get_compatible_items(product_id, limit=6):
    if product_id not in CATALOG:
        return {"error": f"không có sản phẩm {product_id}"}
    ids = _search(f"/recommend/compatible/{product_id}", k=max(1, min(limit, 10)))
    return [summary(CATALOG[i]) for i in ids if i in CATALOG]


def get_policy(topic):
    return {"topic": topic, "text": POLICY[topic]} if topic in POLICY and topic != "_note" else {"error": "không có chủ đề này"}


def lookup_size(category, gender, height_cm=None, weight_kg=None):
    """Tra bảng (không dự đoán): size theo cân nặng và theo chiều cao; lệch nhau → lấy size lớn hơn."""
    rows = SIZE_GUIDE[category][gender]

    def find(v, key):
        if v is None:
            return None
        for i, r in enumerate(rows):
            lo, hi = r[key]
            if lo <= v < hi or (i == len(rows) - 1 and v == hi):
                return i
        return "ngoài bảng"

    w, h = find(weight_kg, "weight_kg"), find(height_cm, "height_cm")
    found = [x for x in (w, h) if isinstance(x, int)]
    if "ngoài bảng" in (w, h) or not found:
        return None
    return rows[max(found)]["size"]


def get_size_guide(category, gender, height_cm=None, weight_kg=None):
    if category not in ("upper", "lower") or gender not in ("M", "F"):
        return {"error": "bảng size chỉ có cho category upper|lower và gender M|F (đầm: dùng bảng áo nữ)"}
    out = {"category": category, "gender": gender, "table": SIZE_GUIDE[category][gender],
           "note": "bảng size chung của shop; size thật từng sản phẩm (nếu có) xem get_product_detail"}
    if height_cm or weight_kg:
        s = lookup_size(category, gender, height_cm, weight_kg)
        out["size_theo_bang"] = s or "ngoài bảng size — khuyên khách liên hệ shop"
    return out


ENUM_CAT = ["upper", "lower", "dress", "other"]
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "search_products",
        "description": "Tìm sản phẩm có thật trong cửa hàng. query = mô tả ngắn kiểu tên sản phẩm bằng tiếng Việt, gồm kiểu dáng/màu/chất "
                       "liệu (vd 'áo sơ mi trắng dài tay', 'chân váy xếp ly đen'); loại đồ, giới tính, giá đưa vào tham số lọc.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "category": {"type": "string", "enum": ENUM_CAT, "description": "upper=áo, lower=quần/chân váy, dress=đầm"},
            "sub": {"type": "string", "enum": ["pants", "shorts", "skirt"], "description": "loại con của lower"},
            "gender": {"type": "string", "enum": ["M", "F"]},
            "min_price": {"type": "integer", "description": "VND"},
            "max_price": {"type": "integer", "description": "VND"},
            "tryon_only": {"type": "boolean", "description": "chỉ lấy sản phẩm hỗ trợ thử đồ ảo"},
            "limit": {"type": "integer", "description": "số sản phẩm, tối đa 10, mặc định 6"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_product_detail", "description": "Chi tiết một sản phẩm (mô tả, size, màu, giá).",
        "parameters": {"type": "object", "properties": {"product_id": {"type": "string"}}, "required": ["product_id"]}}},
    {"type": "function", "function": {
        "name": "get_cart_items", "description": "Các sản phẩm trong giỏ hàng của khách đang chat (chỉ đọc).",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_compatible_items", "description": "Gợi ý sản phẩm phối kèm cho một sản phẩm: áo → quần/chân váy, quần/chân váy → áo.",
        "parameters": {"type": "object", "properties": {"product_id": {"type": "string"}, "limit": {"type": "integer"}},
                       "required": ["product_id"]}}},
    {"type": "function", "function": {
        "name": "get_policy", "description": "Chính sách cửa hàng; xu_huong = ghi chú xu hướng thời trang mùa này do shop tổng hợp (có nguồn).",
        "parameters": {"type": "object", "properties": {
            "topic": {"type": "string", "enum": ["doi_tra", "van_chuyen", "thanh_toan", "thu_do", "xu_huong"]}}, "required": ["topic"]}}},
    {"type": "function", "function": {
        "name": "get_size_guide", "description": "Bảng size chung; truyền chiều cao/cân nặng để tra size theo bảng.",
        "parameters": {"type": "object", "properties": {
            "category": {"type": "string", "enum": ["upper", "lower"]}, "gender": {"type": "string", "enum": ["M", "F"]},
            "height_cm": {"type": "number"}, "weight_kg": {"type": "number"}}, "required": ["category", "gender"]}}},
]


def run_tool(name, args, cart):
    """Chạy tool → (kết quả, tập product_id có trong kết quả)."""
    if name == "search_products":
        res = search_products(**args)
    elif name == "get_product_detail":
        res = get_product_detail(**args)
    elif name == "get_cart_items":
        res = get_cart_items(cart)
    elif name == "get_compatible_items":
        res = get_compatible_items(**args)
    elif name == "get_policy":
        res = get_policy(**args)
    elif name == "get_size_guide":
        res = get_size_guide(**args)
    else:
        res = {"error": f"không có tool {name}"}
    ids = set()
    for x in (res if isinstance(res, list) else res.get("items", [res]) if isinstance(res, dict) else []):
        if isinstance(x, dict) and x.get("product_id") in CATALOG:
            ids.add(x["product_id"])
    return res, ids
