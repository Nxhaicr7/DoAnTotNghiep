"""Try-on service: nhận ảnh người + ảnh sản phẩm, trả ảnh người mặc sản phẩm đó.

Một tiến trình, một GPU, xử lý lần lượt từng yêu cầu. API chi tiết xem README.md.
"""
import io
import threading

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps

from tryon import TryOn

# product_type của catalog-service được hỗ trợ thử đồ (đầm chưa đủ tốt nên không hỗ trợ)
UPPER = ("T_SHIRT", "SHIRT", "POLO", "HOODIE", "SWEATER", "JACKET")
LOWER = ("JEANS", "PANTS", "SHORTS", "SKIRT")

app = FastAPI(title="Try-on service")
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
    if product_type not in UPPER + LOWER:
        raise HTTPException(400, f"không hỗ trợ thử đồ cho product_type={product_type} (chỉ áo, quần, chân váy)")
    category = "upper" if product_type in UPPER else "lower"
    p, c = read_image(person), read_image(cloth)
    with lock:
        n = model.count_people(p)
        if n != 1:
            raise HTTPException(400, "không thấy người trong ảnh" if n == 0 else f"ảnh có {n} người, cần ảnh chỉ có một người")
        if product_type in ("PANTS", "JEANS"):  # quần dài: mask theo dáng quần dài để không giữ dáng đồ ngắn đang mặc
            out, info = model(p, c, category, kind="pants", hem="maxi", shape_mask=True, seed=seed)
        else:
            out, info = model(p, c, category, seed=seed)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=92)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"X-Tryon-Seconds": f"{info['total_s']:.2f}"})
