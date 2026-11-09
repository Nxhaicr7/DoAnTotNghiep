"""Search service: tìm sản phẩm bằng chữ (tiếng Việt/Anh) hoặc bằng ảnh, gợi ý sản phẩm tương tự và đồ phối kèm.

Model: SigLIP2 so400m, phần mã hoá chữ đã fine-tune song ngữ. Vector ảnh của toàn bộ sản phẩm được tính sẵn và nạp vào bộ nhớ
(mỗi dòng là một ảnh; sản phẩm nhiều ảnh thì lấy điểm của ảnh cao nhất). API chi tiết xem README.md.
"""
import io
import os
import re
import threading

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


def local_path(p):
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.join(HERE, p)


MODEL = local_path(os.environ.get("SEARCH_MODEL", "models/siglip2-bilingual"))
INDEX = local_path(os.environ.get("SEARCH_INDEX", "data/search_index.pt"))
VISION = os.environ.get("SEARCH_VISION", "cuda")  # cpu: tiết kiệm ~0,8 GB VRAM nhưng tìm bằng ảnh chậm hơn nhiều
if VISION not in ("cuda", "cpu"):
    raise SystemExit(f"SEARCH_VISION phải là cuda hoặc cpu, đang là {VISION!r}")
if not os.path.exists(INDEX):
    raise SystemExit(f"Không thấy file index {INDEX} (xem README.md)")

VERSION = "siglip2-so400m-bilingual-v1"
MAX_K = 10_000  # đủ lớn để xếp hạng cả catalog, chatbot cần vậy để lọc giá không bị sót
CATEGORIES = ("upper", "lower", "dress", "other")
COMPLEMENT = {"upper": ("lower",), "lower": ("upper",)}

# enum của catalog-service
GENDER = {"MEN": "M", "WOMEN": "F", "UNISEX": "?", "KIDS": "?"}
PRODUCT_TYPES = ("T_SHIRT", "SHIRT", "POLO", "HOODIE", "SWEATER", "JACKET", "JEANS", "PANTS", "SHORTS", "SKIRT", "DRESS",
                 "ACTIVEWEAR", "UNDERWEAR", "SLEEPWEAR")
GROUP = {**dict.fromkeys(("T_SHIRT", "SHIRT", "POLO", "HOODIE", "SWEATER", "JACKET"), "upper"),
         **dict.fromkeys(("JEANS", "PANTS", "SHORTS", "SKIRT"), "lower"), "DRESS": "dress"}

proc = AutoProcessor.from_pretrained(MODEL)
_m = AutoModel.from_pretrained(MODEL, dtype=torch.float16).eval()
text_model = _m.text_model.cuda()
vision_model = _m.vision_model.cuda() if VISION == "cuda" else _m.vision_model.float()
del _m

idx = torch.load(INDEX)
if idx["model_version"] != VERSION:
    raise SystemExit(f"Index {INDEX} được dựng cho model {idx['model_version']}, cần {VERSION}")
vecs = idx["vecs"].cuda().float()
lock = threading.Lock()
app = FastAPI(title="Search service")


def save_index():
    idx["vecs"] = vecs.half().cpu()
    torch.save(idx, INDEX + ".tmp")
    os.replace(INDEX + ".tmp", INDEX)


@torch.no_grad()
def encode_text(q):
    # phải giống lúc train: chữ thường, pad đủ 64 token
    ids = proc(text=[q.lower()], padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"]
    return F.normalize(text_model(input_ids=ids.cuda()).pooler_output.float(), dim=-1)[0]


@torch.no_grad()
def encode_images(ims):
    pv = proc(images=ims, return_tensors="pt")["pixel_values"].to(VISION, next(vision_model.parameters()).dtype)
    return F.normalize(vision_model(pixel_values=pv).pooler_output.float(), dim=-1).cuda()


def name_key(pid):
    """Khoá để gộp các bản khác màu của cùng một mẫu: cùng thương hiệu, tên bỏ phần [..], (..) và đuôi _..."""
    m = idx["meta"][pid]
    return m["brand"], re.sub(r"\[.*?\]|\(.*?\)|_.*$", "", m["name"]).strip().lower()


def rank(q, k, categories=None, gender=None, exclude=None, collapse_variants=False, product_type=None):
    if not 1 <= k <= MAX_K:
        raise HTTPException(400, f"k phải trong khoảng 1..{MAX_K}")
    order = (vecs @ q).sort(descending=True)
    out, seen, keys = [], set(), set()
    if exclude:
        keys.add(name_key(exclude))
    for s, i in zip(order.values.tolist(), order.indices.tolist()):
        pid = idx["ids"][i]
        if pid in seen or pid == exclude:
            continue
        seen.add(pid)
        m = idx["meta"][pid]
        if categories and m["category"] not in categories:
            continue
        if product_type and m["product_type"] != product_type:
            continue
        if gender in ("M", "F") and m["gender"] not in (gender, "?"):
            continue
        if collapse_variants:
            if name_key(pid) in keys:
                continue
            keys.add(name_key(pid))
        out.append(dict(product_id=pid, score=round(s, 4)))
        if len(out) == k:
            break
    return dict(model_version=VERSION, results=out)


def check_filters(category, product_type, gender):
    if category not in (None, *CATEGORIES):
        raise HTTPException(400, f"category phải là {' | '.join(CATEGORIES)}")
    if product_type not in (None, *PRODUCT_TYPES):
        raise HTTPException(400, f"product_type phải là {' | '.join(PRODUCT_TYPES)}")
    gender = GENDER.get(gender, gender)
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


@app.get("/health")
def health():
    return {"ok": True, "model_version": VERSION, "products": len(idx["meta"])}


@app.post("/search/text")
def search_text(body: TextQuery):
    if not body.query.strip():
        raise HTTPException(400, "query rỗng")
    cats, pt, g = check_filters(body.category, body.product_type, body.gender)
    with lock:
        return rank(encode_text(body.query), body.k, cats, g, product_type=pt)


@app.post("/search/image")
def search_image(image: UploadFile = File(...), k: int = Form(20), category: str = Form(None),
                 product_type: str = Form(None), gender: str = Form(None)):
    cats, pt, g = check_filters(category or None, product_type or None, gender or None)
    im = read_image(image)
    with lock:
        return rank(encode_images([im])[0], k, cats, g, product_type=pt)


def product_vector(pid):
    if pid not in idx["meta"]:
        raise HTTPException(404, f"không có sản phẩm {pid}")
    rows = [i for i, x in enumerate(idx["ids"]) if x == pid]
    return F.normalize(vecs[rows].mean(0), dim=-1), idx["meta"][pid]


@app.get("/recommend/similar/{product_id}")
def similar(product_id: str, k: int = 10):
    with lock:
        q, m = product_vector(product_id)
        return rank(q, k, (m["category"],), m["gender"], exclude=product_id, collapse_variants=True)


@app.get("/recommend/compatible/{product_id}")
def compatible(product_id: str, k: int = 10):
    with lock:
        q, m = product_vector(product_id)
        if m["category"] not in COMPLEMENT:
            return dict(model_version=VERSION, results=[])
        return rank(q, k, COMPLEMENT[m["category"]], m["gender"], exclude=product_id, collapse_variants=True)


@app.put("/products/{product_id}")
def upsert(product_id: str, images: list[UploadFile] = File(...), product_type: str = Form(None), gender: str = Form(None),
           name: str = Form(""), brand: str = Form("")):
    global vecs
    product_type, gender = product_type or None, gender or None
    if product_type not in (None, *PRODUCT_TYPES) or gender not in (None, *GENDER):
        raise HTTPException(400, f"product_type phải là {' | '.join(PRODUCT_TYPES)}; gender phải là {' | '.join(GENDER)}")
    ims = [read_image(f) for f in images]
    with lock:
        new = encode_images(ims)
        keep = [i for i, x in enumerate(idx["ids"]) if x != product_id]  # thay toàn bộ ảnh cũ của sản phẩm
        idx["ids"] = [idx["ids"][i] for i in keep] + [product_id] * len(ims)
        vecs = torch.cat([vecs[keep], new])
        idx["meta"][product_id] = dict(category=GROUP.get(product_type, "other"), product_type=product_type,
                                       gender=GENDER.get(gender, "?"), name=name, brand=brand)
        save_index()
    return {"ok": True, "product_id": product_id, "images": len(ims)}


@app.delete("/products/{product_id}")
def delete(product_id: str):
    global vecs
    with lock:
        if product_id in idx["meta"]:
            keep = [i for i, x in enumerate(idx["ids"]) if x != product_id]
            idx["ids"] = [idx["ids"][i] for i in keep]
            vecs = vecs[keep]
            del idx["meta"][product_id]
            save_index()
    return {"ok": True}
