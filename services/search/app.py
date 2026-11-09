"""API tìm kiếm + gợi ý sản phẩm cho backend (SigLIP2 so400m song ngữ đã fine-tune, PROJECT_STATUS mục 44).

Chạy (thư mục gốc repo):
  ~/miniconda3/envs/idvision/bin/python -m uvicorn services.search.app:app --host 0.0.0.0 --port 8002
Biến môi trường (tuỳ chọn; đặt trong file .env ở thư mục gốc repo, mẫu .env.example):
  SEARCH_MODEL   mặc định runs/siglip/so400m_all/merged
  SEARCH_INDEX   mặc định train_data/siglip/search_index.pt (chưa có → tự dựng từ pairs_final_all.jsonl + vector catalog tính sẵn,
                 thông tin sản phẩm lấy từ train_data/products.jsonl)
  SEARCH_VISION  cuda | cpu — nơi chạy phần mã hoá ảnh (chỉ dùng cho tìm bằng ảnh và PUT /products).
                 cuda: service 2,4 GB VRAM, ~40–90 ms/ảnh; cpu: service 1,6 GB VRAM, ~1,2 s/ảnh. Mặc định cuda.
                 (Đã đo chạy cùng service thử đồ trên RTX 4060 8 GB: 4,2 + 2,4 GB, cả GPU 6,7 GB → vừa.)

ID sản phẩm: index ban đầu dùng `id` trong products.jsonl (duy nhất trên mọi shop). Backend NÊN dùng luôn id này làm khoá.
Nếu backend dùng ID khác: trỏ SEARCH_INDEX sang file MỚI (rỗng sẽ tự dựng từ jsonl → phải xoá hết id cũ bằng DELETE) rồi PUT lại
từng sản phẩm — nếu chỉ PUT thêm thì mỗi sản phẩm xuất hiện 2 lần dưới 2 id mà không báo lỗi.
PUT /products nên gửi ẢNH SẢN PHẨM TRẢI PHẲNG (ảnh catalog ban đầu cũng là ảnh trải phẳng), không gửi ảnh người mẫu.

Vector sản phẩm nằm trong bộ nhớ (một ma trận, mỗi dòng = một ảnh sản phẩm; một sản phẩm có thể nhiều ảnh, điểm sản phẩm = điểm
ảnh cao nhất) và được lưu ra file SEARCH_INDEX kèm model_version. Phần ảnh của model bị khoá khi train nên vector ảnh catalog tính bằng
model gốc dùng được luôn.

POST /search/text   JSON {"query": "áo sơ mi nam kẻ sọc", "k": 20, "product_type": "SHIRT", "gender": "MEN"}
POST /search/image  multipart: image (file), k, product_type, category, gender (form, tuỳ chọn)
GET  /recommend/similar/{product_id}?k=10      sản phẩm tương tự: cùng loại, cùng giới tính, bỏ chính nó + bản khác màu
GET  /recommend/compatible/{product_id}?k=10   sản phẩm phối kèm: áo → quần/chân váy, quần/chân váy → áo; đầm/khác → []
  Bộ lọc (đều tuỳ chọn): product_type = enum ProductType của catalog-service (lọc đúng loại); category = nhóm upper | lower |
  dress | other (chatbot dùng); gender = MEN | WOMEN (hoặc M | F; sản phẩm UNISEX/không rõ vẫn được giữ khi lọc giới tính).
  k tối đa MAX_K (10.000 ≥ cả catalog). Giá/tồn kho KHÔNG có ở đây → backend lọc trên danh sách trả về (lấy k lớn hơn số cần
  hiển thị; chatbot lấy k = MAX_K tức xếp hạng CẢ catalog rồi mới lọc giá, để không sót sản phẩm khi lọc giá chặt).
→ 200 {"model_version": ..., "results": [{"product_id": "...", "score": 0.123}, ...]} (điểm giảm dần, không trùng sản phẩm)
→ 404 nếu product_id không có trong index (recommend).

PUT    /products/{product_id}  multipart: images (1..n file), product_type, gender (MEN|WOMEN|UNISEX|KIDS), name, brand
       (đều tuỳ chọn trừ images; thiếu product_type → nhóm "other", không có trong gợi ý phối kèm)
       Thêm/cập nhật sản phẩm: mã hoá ảnh, THAY TOÀN BỘ ảnh cũ của sản phẩm này, lưu file. Gọi lại với cùng dữ liệu → cùng kết quả.
DELETE /products/{product_id}  xoá khỏi index (không có → vẫn 200).
GET    /health → {"ok": true, "model_version": ..., "products": số sản phẩm}

Quy tắc mã hoá chữ BẮT BUỘC (khớp lúc train): viết thường, padding="max_length", max_length=64, truncation.
"""
import io
import json
import os
import re
import threading

from services.catalog_enums import GENDER, PRODUCT_TYPES, group
from services.envload import load_env

load_env()  # .env gốc repo — trước khi import torch/transformers để biến HF_* trong .env có tác dụng

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from transformers import AutoModel, AutoProcessor  # noqa: E402

MODEL = os.environ.get("SEARCH_MODEL", "runs/siglip/so400m_all/merged")
INDEX = os.environ.get("SEARCH_INDEX", "train_data/siglip/search_index.pt")
VISION = os.environ.get("SEARCH_VISION", "cuda")
if VISION not in ("cuda", "cpu"):  # báo ngay lúc khởi động, không để tìm bằng ảnh hỏng ở yêu cầu đầu tiên
    raise SystemExit(f"SEARCH_VISION phải là cuda | cpu, đang là {VISION!r}")
VERSION = "siglip2-so400m-bilingual-v1"  # đổi khi đổi model → index cũ bị dựng lại
SEED_ROWS = "pairs_final_all.jsonl"
SEED_VECS = "train_data/siglip/catalog_siglip2-so400m-patch14-384.pt"  # thứ tự = dòng của SEED_ROWS
SEED_PRODUCTS = "train_data/products.jsonl"  # loại (product_type), giới tính, tên, thương hiệu của từng id
CATEGORIES = ("upper", "lower", "dress", "other")
COMPLEMENT = {"upper": ("lower",), "lower": ("upper",)}

proc = AutoProcessor.from_pretrained(MODEL)
_m = AutoModel.from_pretrained(MODEL, dtype=torch.float16).eval()
text_model = _m.text_model.cuda()
vision_model = _m.vision_model.to(VISION) if VISION == "cuda" else _m.vision_model.float()
del _m
lock = threading.Lock()
MAX_K = 10_000  # trước 11-07 là 100 → chatbot lọc giá trên top-100 bị sót sản phẩm (PROJECT_STATUS mục 46)


def load_index():
    if os.path.exists(INDEX):
        d = torch.load(INDEX)
        if d["model_version"] == VERSION and "product_type" in next(iter(d["meta"].values())):  # index cũ chưa có loại → dựng lại
            return d
    rows, vecs = [json.loads(l) for l in open(SEED_ROWS)], torch.load(SEED_VECS)
    prods = {p["id"]: p for p in map(json.loads, open(SEED_PRODUCTS))}
    seen, keep = set(), []
    for i, r in enumerate(rows):  # cùng sản phẩm lặp nhiều dòng (khác ảnh người) → giữ mỗi ảnh sản phẩm một lần
        if (r["id"], r["cloth"]) not in seen:
            seen.add((r["id"], r["cloth"]))
            keep.append(i)
    meta = {}
    for i in keep:
        p = prods[rows[i]["id"]]
        meta.setdefault(p["id"], dict(category=p["category"], product_type=p["product_type"], gender=p["gender"],
                                      name=p["name"], brand=p["brand"]))
    d = dict(model_version=VERSION, ids=[rows[i]["id"] for i in keep], vecs=vecs[keep], meta=meta)
    save_index(d)
    return d


def save_index(d):
    torch.save(dict(d, vecs=d["vecs"].half().cpu()), INDEX + ".tmp")
    os.replace(INDEX + ".tmp", INDEX)


idx = load_index()
vecs = idx["vecs"].cuda().float()
app = FastAPI(title="Fashion Search (SigLIP2 song ngữ)")


@torch.no_grad()
def encode_text(q):
    ids = proc(text=[q.lower()], padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"]
    return F.normalize(text_model(input_ids=ids.cuda()).pooler_output.float(), dim=-1)[0]


@torch.no_grad()
def encode_images(ims):
    pv = proc(images=ims, return_tensors="pt")["pixel_values"].to(VISION, next(vision_model.parameters()).dtype)
    return F.normalize(vision_model(pixel_values=pv).pooler_output.float(), dim=-1).cuda()


def name_key(pid):  # gộp bản khác màu: bỏ phần [..] (..) và đuôi "_..." trong tên, cùng thương hiệu
    m = idx["meta"][pid]
    return m["brand"], re.sub(r"\[.*?\]|\(.*?\)|_.*$", "", m["name"]).strip().lower()


def rank(q, k, categories=None, gender=None, exclude=None, collapse_variants=False, product_type=None):
    """Điểm cosine mọi ảnh → gộp theo sản phẩm (lấy điểm cao nhất) → lọc → k sản phẩm đầu."""
    if not 1 <= k <= MAX_K:
        raise HTTPException(400, f"k phải trong 1..{MAX_K}")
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
    """→ (nhóm cần lọc, product_type, giới tính M|F|None)."""
    if category not in (None, *CATEGORIES):
        raise HTTPException(400, f"category phải là {' | '.join(CATEGORIES)}")
    if product_type not in (None, *PRODUCT_TYPES):
        raise HTTPException(400, f"product_type phải là {' | '.join(PRODUCT_TYPES)}")
    gender = GENDER.get(gender, gender)
    if gender not in (None, "M", "F"):
        raise HTTPException(400, "gender phải là MEN | WOMEN (hoặc M | F)")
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
    product_type, gender = product_type or None, gender or None  # form gửi ô trống ("") = không có
    if product_type not in (None, *PRODUCT_TYPES) or gender not in (None, *GENDER):
        raise HTTPException(400, f"product_type phải là {' | '.join(PRODUCT_TYPES)}; gender phải là {' | '.join(GENDER)}")
    ims = [read_image(f) for f in images]
    with lock:
        new = encode_images(ims)
        keep = [i for i, x in enumerate(idx["ids"]) if x != product_id]
        idx["ids"] = [idx["ids"][i] for i in keep] + [product_id] * len(ims)
        vecs = torch.cat([vecs[keep], new])
        idx["meta"][product_id] = dict(category=group(product_type), product_type=product_type,
                                       gender=GENDER.get(gender, "?"), name=name, brand=brand)
        idx["vecs"] = vecs
        save_index(idx)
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
            idx["vecs"] = vecs
            save_index(idx)
    return {"ok": True}
