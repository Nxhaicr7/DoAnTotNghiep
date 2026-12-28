"""Search service: tìm sản phẩm bằng chữ (tiếng Việt/Anh) hoặc bằng ảnh, gợi ý sản phẩm tương tự và đồ phối kèm.

Model: SigLIP2 so400m, phần mã hoá chữ đã fine-tune song ngữ. Vector ảnh và meta sản phẩm nằm trong Postgres + pgvector
(ai_database; mỗi dòng vector là một ảnh, sản phẩm nhiều ảnh thì lấy điểm của ảnh cao nhất). API chi tiết xem README.md.
"""
import io
import os
import re
import threading
from contextlib import asynccontextmanager

from dotenv import dotenv_values

HERE = os.path.dirname(os.path.abspath(__file__))
for _k, _v in dotenv_values(os.path.join(HERE, ".env")).items():  # nạp trước torch/transformers để biến HF_* có tác dụng
    if _v:
        os.environ[_k] = _v

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from transformers import AutoModel, AutoProcessor  # noqa: E402

import ai_store  # noqa: E402
import catalog_sync  # noqa: E402


def local_path(p):
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.join(HERE, p)


MODEL = local_path(os.environ.get("SEARCH_MODEL", "models/siglip2-bilingual"))
VISION = os.environ.get("SEARCH_VISION", "cuda")  # cpu: tiết kiệm ~0,8 GB VRAM nhưng tìm bằng ảnh chậm hơn nhiều
if VISION not in ("cuda", "cpu"):
    raise SystemExit(f"SEARCH_VISION phải là cuda hoặc cpu, đang là {VISION!r}")

GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://localhost:8080")
VERSION = "siglip2-so400m-bilingual-v1"
MAX_K = 10_000  # đủ lớn để xếp hạng cả catalog, chatbot cần vậy để lọc giá không bị sót
CATEGORIES = ("upper", "lower", "dress", "other")
COMPLEMENT = {"upper": ("lower",), "lower": ("upper",)}

PRODUCT_TYPES = ("T_SHIRT", "SHIRT", "POLO", "HOODIE", "SWEATER", "JACKET", "JEANS", "PANTS", "SHORTS", "SKIRT", "DRESS",
                 "ACTIVEWEAR", "UNDERWEAR", "SLEEPWEAR")

proc = AutoProcessor.from_pretrained(MODEL)
_m = AutoModel.from_pretrained(MODEL, dtype=torch.float16).eval()
text_model = _m.text_model.cuda()
vision_model = _m.vision_model.cuda() if VISION == "cuda" else _m.vision_model.float()
del _m

DATABASE_URL = os.environ.get("AI_DATABASE_URL", "postgresql://root:root@localhost:5440/ai_database")
db = ai_store.connect(DATABASE_URL)
lock = threading.Lock()  # một connection DB và một GPU dùng chung cho mọi request và consumer


def live_db():
    """Chỉ gọi khi đang giữ lock."""
    global db
    db = ai_store.ensure_connected(db, DATABASE_URL)
    return db


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=catalog_sync.consume_forever, args=(sync_from_catalog,), daemon=True).start()
    yield


app = FastAPI(title="Search service", lifespan=lifespan)


@torch.no_grad()
def encode_text(q):
    # phải giống lúc train: chữ thường, pad đủ 64 token
    ids = proc(text=[q.lower()], padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"]
    return F.normalize(text_model(input_ids=ids.cuda()).pooler_output.float(), dim=-1)[0]


@torch.no_grad()
def encode_images(ims):
    pv = proc(images=ims, return_tensors="pt")["pixel_values"].to(VISION, next(vision_model.parameters()).dtype)
    return F.normalize(vision_model(pixel_values=pv).pooler_output.float(), dim=-1).cuda()


def rank(q, k, **filters):
    if not 1 <= k <= MAX_K:
        raise HTTPException(400, f"k phải trong khoảng 1..{MAX_K}")
    return dict(model_version=VERSION, results=ai_store.search(live_db(), q, k, **filters))


def check_filters(category, product_type, gender):
    if category not in (None, *CATEGORIES):
        raise HTTPException(400, f"category phải là {' | '.join(CATEGORIES)}")
    if product_type not in (None, *PRODUCT_TYPES):
        raise HTTPException(400, f"product_type phải là {' | '.join(PRODUCT_TYPES)}")
    gender = ai_store.GENDER.get(gender, gender)
    if gender not in (None, "M", "F"):
        raise HTTPException(400, "gender phải là MEN hoặc WOMEN")
    return ((category,) if category else None), product_type, gender


def read_image(f: UploadFile):
    try:
        return ImageOps.exif_transpose(Image.open(io.BytesIO(f.file.read()))).convert("RGB")
    except Exception:
        raise HTTPException(400, f"không đọc được ảnh {f.filename}")


class TextQuery(BaseModel):
    query: str
    k: int = 20
    category: str | None = None
    product_type: str | None = None
    gender: str | None = None
    min_price: int | None = None
    max_price: int | None = None
    tryon_only: bool = False


@app.get("/health")
def health():
    with lock:
        return {"ok": True, "model_version": VERSION, "products": ai_store.count_products(live_db())}


@app.post("/search/text")
def search_text(body: TextQuery):
    if not body.query.strip():
        raise HTTPException(400, "query rỗng")
    cats, pt, g = check_filters(body.category, body.product_type, body.gender)
    with lock:
        return rank(encode_text(body.query).tolist(), body.k, categories=cats, gender=g, product_type=pt,
                    min_price=body.min_price, max_price=body.max_price, tryon_only=body.tryon_only)


@app.post("/search/image")
def search_image(image: UploadFile = File(...), k: int = Form(20), category: str = Form(None), product_type: str = Form(None),
                 gender: str = Form(None), min_price: int = Form(None), max_price: int = Form(None), tryon_only: bool = Form(False)):
    cats, pt, g = check_filters(category or None, product_type or None, gender or None)
    im = read_image(image)
    with lock:
        return rank(encode_images([im])[0].tolist(), k, categories=cats, gender=g, product_type=pt,
                    min_price=min_price, max_price=max_price, tryon_only=tryon_only)


def recommend(product_id, k, complement):
    with lock:
        product = ai_store.get_product(live_db(), product_id)
        if product is None:
            raise HTTPException(404, f"không có sản phẩm {product_id}")
        categories = COMPLEMENT.get(product["category"], ()) if complement else (product["category"],)
        if not categories:
            return dict(model_version=VERSION, results=[])
        return rank(ai_store.product_vector(db, product_id), k, categories=categories, gender=product["gender"],
                    exclude=product_id, collapse_variants=True)


@app.get("/recommend/similar/{product_id}")
def similar(product_id: str, k: int = 10):
    return recommend(product_id, k, complement=False)


@app.get("/recommend/compatible/{product_id}")
def compatible(product_id: str, k: int = 10):
    return recommend(product_id, k, complement=True)


def upsert_product(product_id, ims, product_type, gender, name, brand, extra=None):
    """ims=None: chỉ cập nhật meta, giữ vector ảnh cũ (sản phẩm phải đã có trong DB)."""
    row = ai_store.product_row(product_type, gender, name, brand, **(extra or {}))
    with lock:
        embeddings = None if ims is None else encode_images(ims).tolist()
        ai_store.upsert_product(live_db(), product_id, row, embeddings, VERSION)


def delete_product(product_id):
    with lock:
        ai_store.delete_product(live_db(), product_id)


@app.put("/products/{product_id}")
def upsert(product_id: str, images: list[UploadFile] = File(...), product_type: str = Form(None), gender: str = Form(None),
           name: str = Form(""), brand: str = Form("")):
    product_type, gender = product_type or None, gender or None
    if product_type not in (None, *PRODUCT_TYPES) or gender not in (None, *ai_store.GENDER):
        raise HTTPException(400, f"product_type phải là {' | '.join(PRODUCT_TYPES)}; gender phải là {' | '.join(ai_store.GENDER)}")
    ims = [read_image(f) for f in images]
    upsert_product(product_id, ims, product_type, gender, name, brand)
    return {"ok": True, "product_id": product_id, "images": len(ims)}


@app.delete("/products/{product_id}")
def delete(product_id: str):
    delete_product(product_id)
    return {"ok": True}


def stored_product(product_id):
    with lock:
        return ai_store.get_product(live_db(), product_id)


def sync_from_catalog(product_id):
    def upsert_from_catalog(pid, image_bytes, meta):
        ims = None if image_bytes is None else [ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB") for b in image_bytes]
        product_type = meta["product_type"] if meta["product_type"] in PRODUCT_TYPES else None
        extra = {k: meta[k] for k in ("price_vnd", "colors", "image_urls")}
        upsert_product(pid, ims, product_type, meta["gender"], meta["name"], meta["brand"], extra)

    catalog_sync.sync_product(product_id, GATEWAY_URL, stored_product, upsert_from_catalog, delete_product)
