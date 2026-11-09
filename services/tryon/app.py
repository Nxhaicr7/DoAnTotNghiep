"""API thử đồ cho backend. Một tiến trình, một GPU, xử lý lần lượt (lock) — đủ cho đồ án chạy local.

Chạy (thư mục gốc repo):
  ~/vton_bench/.venv_cat/bin/python -m uvicorn services.tryon.app:app --host 0.0.0.0 --port 8001
  (mặc định dùng ckpt fine-tune của đồ án runs/wise_ft3/a07; đổi bằng biến VTON_UNET)

POST /tryon  (multipart/form-data)
  person       : file ảnh người (jpg/png/webp)
  cloth        : file ảnh sản phẩm (ảnh trải phẳng hoặc ảnh shop)
  product_type : enum ProductType của catalog-service. Hỗ trợ: T_SHIRT, SHIRT, POLO, HOODIE, SWEATER, JACKET (áo);
                 JEANS, PANTS (quần dài — mask theo dáng quần dài, PROJECT_STATUS mục 33); SHORTS, SKIRT.
                 DRESS và loại khác → 400 (đầm: chấm mù cuối chỉ 52% dùng được, PROJECT_STATUS mục 42).
  seed         : (tuỳ chọn) số nguyên, mặc định 42
→ 200 image/jpeg (cùng kích thước ảnh người gửi lên). Header X-Tryon-Seconds = thời gian xử lý (giây).
→ 400 nếu product_type không hỗ trợ, ảnh không đọc được, hoặc ảnh người KHÔNG có người / có từ 2 người trở lên (đếm bằng
        DensePose, trong vùng ảnh được cắt 3:4 để thử đồ) — chi tiết lỗi trong trường "detail".
GET /health → {"ok": true}
"""
import io
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tryon.py, shape_mask.py import dạng module cấp cao nhất

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import Response  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from services.catalog_enums import group  # noqa: E402
from tryon import TryOn  # noqa: E402

app = FastAPI(title="Virtual Try-On (DeCo-VTON)")
model = TryOn()
lock = threading.Lock()


def read_image(f: UploadFile):
    try:
        return ImageOps.exif_transpose(Image.open(io.BytesIO(f.file.read()))).convert("RGB")
    except Exception:
        raise HTTPException(400, f"không đọc được ảnh {f.filename}")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/tryon")
def tryon(person: UploadFile = File(...), cloth: UploadFile = File(...), product_type: str = Form(...),
          seed: int = Form(42)):
    category = group(product_type)
    if category not in ("upper", "lower"):
        raise HTTPException(400, f"không hỗ trợ thử đồ cho product_type={product_type} (chỉ áo, quần, chân váy)")
    p, c = read_image(person), read_image(cloth)
    with lock:
        n = model.count_people(p)
        if n != 1:
            raise HTTPException(400, "không thấy người trong ảnh" if n == 0 else f"ảnh có {n} người — cần ảnh chỉ có một người")
        if product_type in ("PANTS", "JEANS"):  # quần dài → mask theo dáng quần dài
            out, info = model(p, c, category, kind="pants", hem="maxi", shape_mask=True, seed=seed)
        else:
            out, info = model(p, c, category, seed=seed)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=92)
    return Response(buf.getvalue(), media_type="image/jpeg",
                    headers={"X-Tryon-Seconds": f"{info['total_s']:.2f}"})
