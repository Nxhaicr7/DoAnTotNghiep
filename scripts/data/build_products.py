"""Dựng file dữ liệu sản phẩm DUY NHẤT của web: train_data/products.jsonl (1 dòng = 1 sản phẩm, 6.020 sp).
Bỏ 96 sp có ảnh dataset lỗi trong data/catalog_hidden_2026-12-03.json (PROJECT_STATUS mục 61).

Nguồn: pairs_final_all.jsonl (ảnh, loại, giới tính — đúng bộ sản phẩm của index tìm kiếm) + meta crawl gốc của từng shop
(giá, màu, size, mô tả). Ghép theo (source, id) — id số của các shop khác nhau có thể trùng nhau.
Chỉ ghi trường CÓ THẬT trong dữ liệu crawl; thiếu thì null. Tồn kho KHÔNG có trong crawl → backend quản lý.

Trường: id (khoá, = product_id của service tìm kiếm), source, name (gốc), name_vi, brand, category (upper|lower|dress|other),
  sub (pants|shorts|skirt|null), product_type (enum ProductType của catalog-service: T_SHIRT, SHIRT, POLO, HOODIE, SWEATER,
  JACKET, JEANS, PANTS, SHORTS, SKIRT, DRESS; bộ đồ "other" → null), gender (M|F|?), price_vnd (shop Hàn: quy đổi, xem
  price_note), price_original, currency, colors / sizes / description (chỉ shop VN có, còn lại null), url (trang gốc),
  images.product (ảnh trải phẳng) / images.model (ảnh người mẫu), tryon.supported (áo + quần/chân váy; backend gửi
  product_type cho service thử đồ).
Chạy: python3 scripts/data/build_products.py
Tên tiếng Việt (name_vi) của sản phẩm shop Hàn lấy từ train_data/product_names_vi.json nếu có
(scripts/data/translate_product_names.py); shop VN thì name_vi = name.
"""
import glob
import json
import os
import re

PAIRS = "data/pairs_final_all.jsonl"
HIDDEN = "data/catalog_hidden_2026-12-03.json"  # sp có ảnh dataset lỗi → không đưa lên web (PROJECT_STATUS mục 61)
OUT = "train_data/products.jsonl"
NAMES_VI = "train_data/product_names_vi.json"
KRW_TO_VND = 18  # tỉ giá cố định để quy đổi giá shop Hàn (ghi rõ trong price_note)
SHOP_GENDER = {"aristino.com": "M", "biluxury.vn": "M", "torano.vn": "M",  # shop chỉ bán đồ nam / chỉ bán đồ nữ
               "dottie.vn": "F", "marcfashion.vn": "F", "nemshop.vn": "F"}


def load_meta():
    meta = {}
    for l in open("Asia_shops/musinsa/meta.jsonl"):
        d = json.loads(l)
        meta[("musinsa", str(d["goodsNo"]))] = d
    for l in open("Asia_shops/29cm/meta.jsonl"):
        d = json.loads(l)
        meta[("29cm", str(d["id"]))] = d
    for f in glob.glob("VN_shops/haravan/*/meta.jsonl"):
        shop = f.split("/")[2]
        for l in open(f):
            d = json.loads(l)
            meta[(shop, str(d["id"]))] = d
    return meta


def vn_gender(title, tags):
    """Giới tính shop VN: lấy từ tên ("Áo Polo Nam ...") rồi tới tag đứng riêng "Nam"/"Nữ"; không rõ → "?"."""
    t = re.sub(r"việt nam", "", title.lower())
    m, f = re.search(r"\bnam\b", t), re.search(r"\bnữ\b", t)
    if bool(m) != bool(f):
        return "M" if m else "F"
    tags = {x.strip().lower() for x in (tags or "").split(",")}
    if ("nam" in tags) != ("nữ" in tags):
        return "M" if "nam" in tags else "F"
    return "?"


UPPER_TYPES = [  # (từ khoá trong tên tiếng Việt, ProductType) — thứ tự = ưu tiên; không khớp → T_SHIRT (vd "áo tay dài")
    (r"hoodie", "HOODIE"), (r"polo|rugby", "POLO"),
    (r"khoác|blazer|vest|gile|jacket|bomber|anorak|suits?|măng tô|parka|phao", "JACKET"),
    (r"sơ mi|blouse", "SHIRT"),
    (r"len|cardigan|sweater|nỉ|sweatshirt|pullover|crewneck|fleece|dệt kim|knit", "SWEATER"),
]


def product_type(cat, sub, name):
    n = name.lower()
    if cat == "upper":
        return next((t for pat, t in UPPER_TYPES if re.search(rf"\b(?:{pat})\b", n)), "T_SHIRT")
    if cat == "lower":
        if sub in ("skirt", "shorts"):
            return sub.upper()
        return "JEANS" if re.search(r"\b(?:jeans?|denim|bò)\b", n) else "PANTS"
    return "DRESS" if cat == "dress" else None


def option_values(d, keys):
    for o in d.get("options") or []:
        if any(k in o["name"].lower() for k in keys):
            return o["values"]
    return None


def clean_desc(s):
    return re.sub(r"\s+", " ", s or "").strip() or None


def main():
    meta = load_meta()
    names_vi = json.load(open(NAMES_VI)) if os.path.exists(NAMES_VI) else {}
    rows = [json.loads(l) for l in open(PAIRS)]
    hidden = {(h["source"], h["id"]) for h in json.load(open(HIDDEN))}
    prods = {}
    for r in rows:
        if (r["source"], r["id"]) in hidden:
            continue
        key = (r["source"], r["id"])
        p = prods.get(key)
        if p is None:
            p = prods[key] = dict(r=r, cloth=[], person=[])
        if r["cloth"] not in p["cloth"]:
            p["cloth"].append(r["cloth"])
        if r["person"] not in p["person"]:
            p["person"].append(r["person"])

    out, missing = [], []
    for (src, pid), p in prods.items():
        r, m = p["r"], meta.get((src, pid))
        if m is None:
            missing.append((src, pid))
            continue
        cat, sub = r["norm_cat"], r.get("sub")
        rec = dict(id=pid, source=src, name=r["name"], name_vi=None, brand=r["brand"], category=cat, sub=sub,
                   product_type=None, gender=r["gender"], price_vnd=None, price_original=None, currency=None,
                   price_note=None, colors=None, sizes=None, description=None, url=m.get("url"),
                   images=dict(product=p["cloth"], model=p["person"]), tryon=dict(supported=cat in ("upper", "lower")))
        if src in ("musinsa", "29cm"):
            krw = m["price"]
            rec.update(price_original=krw, currency="KRW", price_vnd=round(krw * KRW_TO_VND, -3),
                       price_note=f"quy đổi từ {krw} KRW, tỉ giá cố định {KRW_TO_VND}")
            rec["name_vi"] = names_vi.get(f"{src}:{pid}")
        else:
            prices = [int(float(v["price"])) for v in m.get("variants") or [] if float(v["price"]) > 0]
            if prices:
                rec.update(price_vnd=min(prices), price_original=min(prices), currency="VND")
            rec.update(name_vi=r["name"], colors=option_values(m, ("màu", "color")),
                       sizes=option_values(m, ("kích thước", "size", "cỡ")), description=clean_desc(m.get("description")))
            if rec["gender"] == "?":
                rec["gender"] = vn_gender(m.get("title", r["name"]), m.get("tags"))
            if rec["gender"] == "?":
                rec["gender"] = SHOP_GENDER.get(src, "?")
        rec["product_type"] = product_type(cat, sub, rec["name_vi"] or rec["name"])
        out.append(rec)

    assert not missing, f"thiếu meta: {missing[:5]}"
    ids = [x["id"] for x in out]
    assert len(ids) == len(set(ids)), "id trùng giữa các shop — cần đổi khoá"
    with open(OUT + ".tmp", "w") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    os.replace(OUT + ".tmp", OUT)
    print(f"{len(out)} sản phẩm → {OUT}; thiếu giá {sum(x['price_vnd'] is None for x in out)}; "
          f"giới tính '?' {sum(x['gender'] == '?' for x in out)}; thiếu name_vi {sum(not x['name_vi'] for x in out)}")


if __name__ == "__main__":
    main()
