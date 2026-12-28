"""Truy cập ai_database (Postgres + pgvector). Không import torch để test được độc lập; app.py truyền vector dạng list/ndarray."""
import re

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

DIMENSION = 1152  # SigLIP2 so400m; seed_db.py kiểm lại với search_index.pt
# enum của catalog-service
GENDER = {"MEN": "M", "WOMEN": "F", "UNISEX": "?", "KIDS": "?"}
GROUP = {**dict.fromkeys(("T_SHIRT", "SHIRT", "POLO", "HOODIE", "SWEATER", "JACKET"), "upper"),
         **dict.fromkeys(("JEANS", "PANTS", "SHORTS", "SKIRT"), "lower"), "DRESS": "dress"}
TRYON_TYPES = ("T_SHIRT", "SHIRT", "POLO", "HOODIE", "SWEATER", "JACKET", "JEANS", "PANTS", "SHORTS", "SKIRT")  # = apps/storefront/src/api/ai.ts

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS ai_product (
    id text PRIMARY KEY,
    name text NOT NULL,
    brand text NOT NULL,
    product_type text,
    category text NOT NULL,
    gender text NOT NULL,
    price_vnd bigint,
    colors jsonb NOT NULL,
    tryon_supported boolean NOT NULL,
    image_urls jsonb NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS ai_product_embedding (
    id bigserial PRIMARY KEY,
    product_id text NOT NULL REFERENCES ai_product(id) ON DELETE CASCADE,
    image_url text NOT NULL,
    embedding vector({DIMENSION}) NOT NULL,
    model_version text NOT NULL
);
CREATE INDEX IF NOT EXISTS ai_product_embedding_product_id ON ai_product_embedding (product_id);
"""
META_COLUMNS = "name, brand, category, product_type, gender, price_vnd, colors, tryon_supported"


def connect(url):
    connection = psycopg.connect(url, autocommit=True, row_factory=dict_row)
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(connection)  # phải sau CREATE EXTENSION vì cần OID của kiểu vector
    connection.execute(SCHEMA)
    return connection


def ensure_connected(connection, url):
    """Trả về connection còn sống: Postgres khởi động lại thì connection cũ hỏng hẳn, phải mở cái mới."""
    try:
        connection.execute("SELECT 1")
        return connection
    except psycopg.OperationalError:
        connection.close()
        return connect(url)


def product_row(product_type, gender, name, brand, price_vnd=None, colors=(), image_urls=()):
    return dict(name=name, brand=brand, category=GROUP.get(product_type, "other"), product_type=product_type,
                gender=GENDER.get(gender, gender if gender in ("M", "F") else "?"), price_vnd=price_vnd, colors=list(colors),
                tryon_supported=product_type in TRYON_TYPES, image_urls=list(image_urls))


def name_key(row):
    """Khoá để gộp các bản khác màu của cùng một mẫu: cùng thương hiệu, tên bỏ phần [..], (..) và đuôi _..."""
    return row["brand"], re.sub(r"\[.*?\]|\(.*?\)|_.*$", "", row["name"]).strip().lower()


def search_query(vector, limit=None, categories=None, product_type=None, gender=None, min_price=None, max_price=None,
                 tryon_only=False, exclude=None):
    """Điểm mỗi sản phẩm = cosine cao nhất trên các ảnh. Trả về (sql, params)."""
    params, conditions = [Vector(vector)], []
    if categories:
        conditions.append("p.category = ANY(%s)")
        params.append(list(categories))
    if product_type:
        conditions.append("p.product_type = %s")
        params.append(product_type)
    if gender in ("M", "F"):
        conditions.append("p.gender IN (%s, '?')")  # unisex/kids ('?') hợp với mọi giới
        params.append(gender)
    if min_price is not None:
        conditions.append("p.price_vnd >= %s")
        params.append(min_price)
    if max_price is not None:
        conditions.append("p.price_vnd <= %s")
        params.append(max_price)
    if tryon_only:
        conditions.append("p.tryon_supported")
    if exclude:
        conditions.append("p.id <> %s")
        params.append(exclude)
    where = "WHERE " + " AND ".join(conditions) if conditions else ""
    sql = (f"SELECT p.id AS product_id, {', '.join('p.' + c for c in META_COLUMNS.split(', '))}, "
           f"1 - MIN(e.embedding <=> %s) AS score FROM ai_product p JOIN ai_product_embedding e ON e.product_id = p.id "
           f"{where} GROUP BY p.id ORDER BY score DESC, p.id")
    if limit:
        sql += " LIMIT %s"
        params.append(limit)
    return sql, params


def collapse(rows, k, seen_keys=()):
    """Giữ bản đầu (điểm cao nhất) của mỗi mẫu, bỏ mẫu có khoá trong seen_keys; rows đã sắp xếp theo điểm."""
    keys, out = set(seen_keys), []
    for row in rows:
        key = name_key(row)
        if key in keys:
            continue
        keys.add(key)
        out.append(row)
        if len(out) == k:
            break
    return out


def search(connection, vector, k, collapse_variants=False, **filters):
    sql, params = search_query(vector, limit=None if collapse_variants else k, **filters)
    rows = [dict(row, score=round(float(row["score"]), 4)) for row in connection.execute(sql, params)]
    if not collapse_variants:
        return rows
    exclude = get_product(connection, filters["exclude"]) if filters.get("exclude") else None
    return collapse(rows, k, [name_key(exclude)] if exclude else ())


def get_product(connection, product_id):
    return connection.execute(f"SELECT id, {META_COLUMNS}, image_urls FROM ai_product WHERE id = %s", [product_id]).fetchone()


def product_vector(connection, product_id):
    """Trung bình vector các ảnh; cosine không phụ thuộc độ dài nên không cần chuẩn hoá lại."""
    return connection.execute("SELECT avg(embedding) AS vector FROM ai_product_embedding WHERE product_id = %s",
                              [product_id]).fetchone()["vector"].to_list()


def count_products(connection):
    return connection.execute("SELECT count(*) AS total FROM ai_product").fetchone()["total"]


def upsert_product(connection, product_id, row, embeddings, model_version):
    """embeddings=None: chỉ cập nhật meta, giữ vector cũ. Ngược lại thay toàn bộ vector của sản phẩm trong cùng transaction."""
    with connection.transaction():
        connection.execute(
            "INSERT INTO ai_product (id, name, brand, product_type, category, gender, price_vnd, colors, tryon_supported, image_urls) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, "
            "brand = EXCLUDED.brand, product_type = EXCLUDED.product_type, category = EXCLUDED.category, "
            "gender = EXCLUDED.gender, price_vnd = EXCLUDED.price_vnd, colors = EXCLUDED.colors, "
            "tryon_supported = EXCLUDED.tryon_supported, image_urls = EXCLUDED.image_urls, updated_at = now()",
            [product_id, row["name"], row["brand"], row["product_type"], row["category"], row["gender"], row["price_vnd"],
             Jsonb(row["colors"]), row["tryon_supported"], Jsonb(row["image_urls"])])
        if embeddings is None:
            return
        connection.execute("DELETE FROM ai_product_embedding WHERE product_id = %s", [product_id])
        urls = row["image_urls"]
        with connection.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO ai_product_embedding (product_id, image_url, embedding, model_version) VALUES (%s, %s, %s, %s)",
                [[product_id, urls[i] if i < len(urls) else "", Vector(vector), model_version]
                 for i, vector in enumerate(embeddings)])


def delete_product(connection, product_id):
    connection.execute("DELETE FROM ai_product WHERE id = %s", [product_id])
