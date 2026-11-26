"""Đo lỗi sót sản phẩm khi lọc giá (PROJECT_STATUS mục 46, lỗi a) — KHÔNG gọi LLM, chỉ gọi tool search_products.

So xếp hạng top-100 rồi lọc (cách cũ) với xếp hạng cả catalog rồi lọc (k=10000, cách mới) trên lưới truy vấn × giới tính × khoảng giá.
Đủ = số kết quả trả về bằng min(limit, số sản phẩm catalog thoả bộ lọc). "Đúng loại" = tên sản phẩm chứa từ khoá của truy vấn
(đo thô độ liên quan: vd hỏi sơ mi mà kho không có sơ mi trong khoảng giá → kết quả đủ nhưng là áo khác).
Cần service tìm kiếm đang chạy ở SEARCH_URL.
  ~/miniconda3/envs/idvision/bin/python scripts/chatbot_eval/price_filter_recall.py
"""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../ai-services/chatbot-service"))
import tools  # noqa: E402

QUERIES = [("áo sơ mi", "upper", None), ("áo thun", "upper", None), ("áo khoác", "upper", None), ("áo len", "upper", None),
           ("quần âu", "lower", "pants"), ("quần jean", "lower", "pants"), ("quần short", "lower", "shorts"),
           ("chân váy", "lower", "skirt"), ("đầm", "dress", None)]
KW = {"áo sơ mi": ["sơ mi"], "áo thun": ["thun", "phông", "polo"], "áo khoác": ["khoác", "jacket", "blazer"],
      "áo len": ["len", "cardigan"], "quần âu": ["quần âu", "quần tây", "slacks"], "quần jean": ["jean", "denim"],
      "quần short": ["short", "đùi", "soóc"], "chân váy": ["chân váy"], "đầm": ["đầm", "váy"]}
GENDERS = ["M", "F"]
PRICES = [(None, 300_000), (None, 500_000), (500_000, 1_000_000), (1_000_000, 2_000_000), (3_000_000, None), (5_000_000, None)]
LIMIT = 6


def run(k):
    def search(query, category, sub, gender, lo, hi):
        ids = tools._search("/search/text", query=query, k=k, category=category, gender=gender)
        return [i for i in ids if i in tools.CATALOG and tools.keep(tools.CATALOG[i], gender, lo, hi, False, sub)][:LIMIT]
    return search


def is_kw(i, q):
    p = tools.CATALOG[i]
    return any(w in (p["name_vi"] or p["name"]).lower() for w in KW[q])


def main():
    old, new, rows = run(100), run(10_000), []
    for (q, cat, sub), g, (lo, hi) in itertools.product(QUERIES, GENDERS, PRICES):
        if cat == "lower" and sub == "skirt" and g == "M":
            continue
        n = sum(p["category"] == cat and tools.keep(p, g, lo, hi, False, sub) for p in tools.CATALOG.values())
        if n == 0:
            continue
        need = min(LIMIT, n)
        n_kw = sum(p["category"] == cat and tools.keep(p, g, lo, hi, False, sub) and is_kw(p["id"], q) for p in tools.CATALOG.values())
        a, b = old(q, cat, sub, g, lo, hi), new(q, cat, sub, g, lo, hi)
        rows.append(dict(query=q, category=cat, sub=sub, gender=g, min_price=lo, max_price=hi, catalog_matches=n, need=need,
                         old=len(a), new=len(b), catalog_kw=n_kw, old_kw=sum(is_kw(i, q) for i in a), new_kw=sum(is_kw(i, q) for i in b), new_extra=[tools.summary(tools.CATALOG[i])["name"] for i in b if i not in a][:3]))
    tot = len(rows)
    res = dict(combos=tot,
               old_full=sum(r["old"] == r["need"] for r in rows), new_full=sum(r["new"] == r["need"] for r in rows),
               old_empty=sum(r["old"] == 0 for r in rows), new_empty=sum(r["new"] == 0 for r in rows),
               old_items=sum(r["old"] for r in rows), new_items=sum(r["new"] for r in rows), need_items=sum(r["need"] for r in rows),
               kw_combos=sum(r["catalog_kw"] > 0 for r in rows),
               old_kw_found=sum(r["catalog_kw"] > 0 and r["old_kw"] > 0 for r in rows),
               new_kw_found=sum(r["catalog_kw"] > 0 and r["new_kw"] > 0 for r in rows),
               no_kw_in_catalog=sum(r["catalog_kw"] == 0 for r in rows),
               rows=rows)
    os.makedirs("results/chatbot", exist_ok=True)
    json.dump(res, open("results/chatbot/price_filter_recall.json", "w"), ensure_ascii=False, indent=1)
    print({k: v for k, v in res.items() if k != "rows"})
    for r in rows:
        if r["old"] < r["need"]:
            print(f"{r['query']:10} {r['gender']} {r['min_price']}-{r['max_price']}: catalog {r['catalog_matches']:4} (đúng loại {r['catalog_kw']:3})  cũ {r['old']}/{r['old_kw']}  mới {r['new']}/{r['new_kw']}  "
                  f"thêm: {r['new_extra']}")


if __name__ == "__main__":
    main()
