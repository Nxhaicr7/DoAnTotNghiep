"""API thử đồ cho backend. Một tiến trình, một GPU, xử lý lần lượt (lock) — đủ cho đồ án chạy local.

Chạy (thư mục services/tryon):
  ~/vton_bench/.venv_cat/bin/uvicorn app:app --host 0.0.0.0 --port 8001
  (mặc định dùng ckpt fine-tune của đồ án runs/wise_ft3/a07; đổi bằng biến VTON_UNET)

POST /tryon  (multipart/form-data)
  person   : file ảnh người (jpg/png/webp)
  cloth    : file ảnh sản phẩm (ảnh trải phẳng hoặc ảnh shop)
  category : upper | lower  (đầm/dress KHÔNG hỗ trợ — chấm mù cuối chỉ 52% dùng được, PROJECT_STATUS mục 42)
  seed     : (tuỳ chọn) số nguyên, mặc định 42
  kind     : (tuỳ chọn) pants | skirt — loại con của sản phẩm (lấy từ dữ liệu sản phẩm)
  hem      : (tuỳ chọn) mini | knee | midi | maxi — độ dài sản phẩm
  Quần dài (kind=pants, hem=maxi) → mask theo dáng quần dài (shape_mask.py): sửa lỗi thử quần dài lên người đang mặc đồ ngắn
  (PROJECT_STATUS mục 33). Loại khác giữ mask gốc.
→ 200 image/jpeg (cùng kích thước ảnh người gửi lên). Header X-Tryon-Seconds = thời gian xử lý (giây).
→ 400 nếu category/kind/hem sai, ảnh không đọc được, hoặc ảnh người KHÔNG có người / có từ 2 người trở lên (đếm bằng DensePose,
        trong vùng ảnh được cắt 3:4 để thử đồ) — chi tiết lỗi trong trường "detail".
GET /health → {"ok": true}
"""
import io
import threading

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps

from tryon import TryOn

app = FastAPI(title="Virtual Try-On (DeCo-VTON)")
model = TryOn()
lock = threading.Lock()
CATEGORIES = ("upper", "lower")  # đầm bị bỏ khỏi phạm vi web (PROJECT_STATUS mục 42)


def read_image(f: UploadFile):
    try:
        return ImageOps.exif_transpose(Image.open(io.BytesIO(f.file.read()))).convert("RGB")
    except Exception:
        raise HTTPException(400, f"không đọc được ảnh {f.filename}")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/tryon")
def tryon(person: UploadFile = File(...), cloth: UploadFile = File(...), category: str = Form(...),
          seed: int = Form(42), kind: str = Form(None), hem: str = Form(None)):
    if category not in CATEGORIES:
        raise HTTPException(400, "category phải là upper | lower (không hỗ trợ đầm)")
    if kind not in (None, "pants", "skirt") or hem not in (None, "mini", "knee", "midi", "maxi"):
        raise HTTPException(400, "kind phải là pants | skirt, hem phải là mini | knee | midi | maxi")
    p, c = read_image(person), read_image(cloth)
    with lock:
        n = model.count_people(p)
        if n != 1:
            raise HTTPException(400, "không thấy người trong ảnh" if n == 0 else f"ảnh có {n} người — cần ảnh chỉ có một người")
        out, info = model(p, c, category, kind=kind, hem=hem, shape_mask=(kind == "pants" and hem == "maxi"), seed=seed)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=92)
    return Response(buf.getvalue(), media_type="image/jpeg",
                    headers={"X-Tryon-Seconds": f"{info['total_s']:.2f}"})
