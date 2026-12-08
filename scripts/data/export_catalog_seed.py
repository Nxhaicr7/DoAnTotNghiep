"""Phương án A (PROJECT_STATUS mục 48): xuất 6.020 sản phẩm của train_data/products.jsonl thành file SQL seed cho catalog-service
(Postgres catalog_database của backend), GIỮ NGUYÊN id sản phẩm = product_id của service AI → không cần bảng đối chiếu id.

Chạy:  python3 scripts/data/export_catalog_seed.py [--image-base http://localhost:9000/fashion-media/ai-products/]
  → train_data/catalog_seed_ai.sql. Nạp SAU seed gốc 02-catalog-seed.sql của backend (dùng lại danh mục cat-* và size-* của nó):
  docker compose exec -T catalog-postgres psql -U root -d catalog_database < catalog_seed_ai.sql
Ảnh: product_image.url = image-base + đường dẫn ảnh trong product_images.zip (scripts/data/export_product_images.py) → giải nén
  rồi chép lên MinIO đúng tiền tố đó, cho phép đọc công khai (xem ai-services/README.md).

Dữ liệu tự đặt (crawl không có — chỉ để web demo chạy được, ghi rõ trong báo cáo):
  - size: mọi sản phẩm bán các size của bảng size chung (ai-services/chatbot-service/data/size_guide.json, nam S–XXL, nữ S–XL); bảng size
    này được nạp thành 4 size_chart để API gợi ý size của backend và chatbot dùng CÙNG một bảng (đầm, bộ đồ → bảng áo).
  - tồn kho 30–120 mỗi size (cố định theo id), khối lượng/kích thước gói hàng theo loại đồ, trạng thái PUBLISHED;
    sp AI có trong DB mà không còn trong products.jsonl (bị ẩn) → ARCHIVED.
Chạy lại nhiều lần an toàn (ON CONFLICT DO NOTHING).
"""
import argparse
import hashlib
import json
import re
import unicodedata

PRODUCTS = "train_data/products.jsonl"
SIZE_GUIDE = "ai-services/chatbot-service/data/size_guide.json"
OUT = "train_data/catalog_seed_ai.sql"
GENDER = {"M": "MEN", "F": "WOMEN"}
CATEGORY = {"T_SHIRT": "cat-thun", "SHIRT": "cat-so-mi", "POLO": "cat-polo", "HOODIE": "cat-hoodie", "SWEATER": "cat-hoodie",
            "JACKET": "cat-ao-khoac", "JEANS": "cat-jeans", "PANTS": "cat-quan-tay", "SHORTS": "cat-short",
            "SKIRT": "cat-chan-vay", "DRESS": "cat-dam"}  # id danh mục trong seed gốc của backend
PACKAGE = {"upper": (300, 30, 25, 4), "lower": (400, 32, 25, 5), "dress": (450, 35, 25, 5), "other": (600, 35, 30, 8)}
MEASURE = {"chest_cm": "chest", "waist_cm": "waist", "hip_cm": "hip"}  # khoảng số đo cơ thể → lấy cận trên làm số đo của size


def slugify(s):
    s = unicodedata.normalize("NFKD", s.replace("đ", "d").replace("Đ", "D"))
    return re.sub(r"[^a-z0-9]+", "-", s.encode("ascii", "ignore").decode().lower()).strip("-")


def sql(v):
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    return "'" + str(v).replace("'", "''") + "'"


def insert(f, table, cols, rows, chunk=1000, update_existing=False):
    for i in range(0, len(rows), chunk):
        f.write(f"INSERT INTO {table} ({', '.join(cols)}, created_at, updated_at) VALUES\n")
        f.write(",\n".join("  (" + ", ".join(map(sql, r)) + ", now(), now())" for r in rows[i:i + chunk]))
        if update_existing:
            assignments = ", ".join(f"{col} = EXCLUDED.{col}" for col in cols if col != "id")
            f.write(f"\nON CONFLICT (id) DO UPDATE SET {assignments}, updated_at = now();\n\n")
        else:
            f.write("\nON CONFLICT DO NOTHING;\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-base", default="http://localhost:9000/fashion-media/ai-products/")
    base = ap.parse_args().image_base
    prods = [json.loads(l) for l in open(PRODUCTS)]
    guide = json.load(open(SIZE_GUIDE))

    charts, chart_rows, chart_sizes = [], [], {}
    for cat, cat_vi in (("upper", "áo"), ("lower", "quần/chân váy")):
        for g in ("M", "F"):
            cid = f"sc-ai-{cat}-{GENDER[g].lower()}"
            charts.append((cid, f"Bảng size {cat_vi} {'nam' if g == 'M' else 'nữ'} (chung)", "CM", GENDER[g], None, True))
            chart_sizes[cid] = [r["size"] for r in guide[cat][g]]
            for r in guide[cat][g]:
                m = {col: r[k][1] for k, col in MEASURE.items() if k in r}
                chart_rows.append((f"scr-ai-{cat}-{GENDER[g].lower()}-{r['size'].lower()}", cid, r["size"], m.get("chest"),
                                   m.get("waist"), m.get("hip"), *r["height_cm"], *r["weight_kg"]))

    brands, brand_id, used = [], {}, set()
    for name in sorted({p["brand"] for p in prods}):
        slug = slugify(name) or "brand-" + hashlib.sha1(name.encode()).hexdigest()[:8]
        while slug in used:
            slug += "-2"
        used.add(slug)
        brand_id[name] = f"brand-ai-{slug}"
        brands.append((brand_id[name], name, slug, True))

    products, images, variants, stock, cats = [], [], [], [], []
    for p in prods:
        pid, g = p["id"], GENDER[p["gender"]]
        name = (p["name_vi"] or p["name"])[:255]
        name = name[0].upper() + name[1:]
        weight, length, width, height = PACKAGE[p["category"]]
        paths = p["images"]["product"] + p["images"]["model"]  # ảnh trải phẳng trước (ảnh chính, gửi service thử đồ)
        products.append((pid, name, p["description"], f"{slugify(name)}-{pid}", brand_id[p["brand"]], "PUBLISHED", False, g,
                         p["product_type"], p["price_vnd"], base + paths[0],
                         f"sc-ai-{'lower' if p['category'] == 'lower' else 'upper'}-{g.lower()}", weight, length, width, height))
        for i, path in enumerate(paths):
            images.append((f"img-ai-{pid}-{i + 1}", pid, base + path, name, i + 1, i + 1, i == 0))
        for s in chart_sizes[products[-1][11]]:
            vid = f"var-ai-{pid}-{s.lower()}"
            variants.append((vid, pid, s, f"AI-{pid}-{s}", p["price_vnd"], True, f"SIZE:size-{s.lower()}", s, f"size-{s.lower()}",
                             weight, length * 10, width * 10, height * 10))
            qty = 30 + int(hashlib.md5(vid.encode()).hexdigest(), 16) % 91
            stock.append((f"inv-ai-{pid}-{s.lower()}", vid, pid, qty, 0, 10))
        if p["product_type"] in CATEGORY:
            cats.append((f"pc-ai-{pid}", pid, CATEGORY[p["product_type"]]))

    with open(OUT, "w") as f:
        f.write(f"-- {len(products)} sản phẩm từ products.jsonl (scripts/data/export_catalog_seed.py). Nạp SAU 02-catalog-seed.sql.\n"
                "BEGIN;\n\n")
        insert(f, "size_chart", ["id", "name", "unit", "gender", "product_type", "active"], charts)
        insert(f, "size_chart_row", ["id", "size_chart_id", "size_code", "chest", "waist", "hip", "height_min", "height_max",
                                     "weight_min", "weight_max"], chart_rows)
        insert(f, "brand", ["id", "name", "slug", "active"], brands)
        insert(f, "product", ["id", "name", "description", "slug", "brand_id", "status", "featured", "gender", "product_type",
                              "base_price", "thumbnail_url", "size_chart_id", "weight", "length", "width", "height"], products,
               update_existing=True)
        f.write("UPDATE product SET published_at = now() WHERE brand_id LIKE 'brand-ai-%' AND published_at IS NULL;\n\n")
        # Sp AI đã nạp từ trước nhưng nay bị ẩn (không còn trong products.jsonl, PROJECT_STATUS mục 61) → gỡ khỏi web.
        f.write("UPDATE product SET status = 'ARCHIVED' WHERE brand_id LIKE 'brand-ai-%' AND NOT (id = ANY(ARRAY[\n"
                + ",".join(sql(r[0]) for r in products) + "\n]));\n\n")
        insert(f, "product_image", ["id", "product_id", "url", "alt_text", "display_order", "sort_order", "is_primary"], images,
               update_existing=True)
        insert(f, "product_variant", ["id", "product_id", "size", "sku", "price", "active", "option_signature", "display_name",
                                      "size_option_id", "weight_gram", "length_mm", "width_mm", "height_mm"], variants)
        insert(f, "inventory", ["id", "variant_id", "product_id", "quantity", "reserved_quantity", "min_threshold"], stock)
        f.write("DELETE FROM product_category WHERE id LIKE 'pc-ai-%';\n\n")
        insert(f, "product_category", ["id", "product_id", "category_id"], cats)
        f.write("COMMIT;\n")
    print(f"{OUT}: {len(products)} sp, {len(brands)} thương hiệu, {len(images)} ảnh, {len(variants)} biến thể (size), "
          f"{len(cats)} gắn danh mục, {len(charts)} bảng size")


if __name__ == "__main__":
    main()
