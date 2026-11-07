# Bàn giao 3 service AI cho backend

Tài liệu cho người tích hợp backend/frontend. Chi tiết từng endpoint (tham số, mã lỗi, ví dụ) nằm trong **docstring đầu mỗi file
`app.py`** — đó là tài liệu API chính thức; file này chỉ hướng dẫn cài, chạy, kiểm tra và các quy tắc tích hợp.

| Service | Thư mục | Cổng | Môi trường Python | GPU (đo trên RTX 4060 Laptop 8 GB) | Thời gian |
|---|---|---|---|---|---|
| Thử đồ ảo | `services/tryon/` | 8001 | `services/tryon/requirements.txt` (Python 3.10) | 4,2 GB | 2,1–3,0 s/ảnh (đo trước khi thêm bước đếm người; sẽ đo lại) |
| Tìm kiếm + gợi ý | `services/search/` | 8002 | `services/requirements-search-chatbot.txt` (Python 3.12) | 2,4 GB (1,6 GB nếu `SEARCH_VISION=cpu`) | chữ ~10 ms, ảnh 55–95 ms |
| Chatbot stylist | `services/chatbot/` | 8003 | như service tìm kiếm | không dùng GPU (gọi OpenAI) | ~2,5 s/lượt |

Chạy thử đồ + tìm kiếm cùng lúc trên một GPU 8 GB: tổng ~6,7 GB → vừa (đã đo). Chatbot cần service tìm kiếm đang chạy.
Thử đồ chậm hẳn (~7 s/ảnh) thường do GPU laptop bị giới hạn công suất: xem `nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv`
khi đang thử đồ — bình thường xung SM vài GHz; nếu kẹt ~780 MHz / ~20 W thì cắm sạc zin, bật chế độ hiệu năng, tắt game/ứng dụng dùng GPU.

## 1. File KHÔNG có trong git (phải lấy riêng)

| Đường dẫn (tính từ thư mục gốc repo) | Dung lượng | Dùng cho | Cách lấy |
|---|---|---|---|
| `runs/wise_ft3/a07/unet/` | 1,7 GB | thử đồ (ckpt fine-tune của đồ án) | xin nhóm AI (Drive) |
| `runs/siglip/so400m_all/merged/` | 4,3 GB | tìm kiếm (model chữ song ngữ đã fine-tune) | xin nhóm AI (Drive) |
| `train_data/siglip/search_index.pt` | 16 MB | tìm kiếm (vector 6.116 sp) | xin nhóm AI; không có thì service tự dựng từ 2 file dưới |
| `train_data/siglip/catalog_siglip2-so400m-patch14-384.pt` | 23 MB | dựng lại index lần đầu (cùng `pairs_final_all.jsonl` — file này CÓ trong git) | xin nhóm AI |
| `product_images.zip` → giải nén ở thư mục gốc repo | 2,1 GB (16.738 ảnh) | ảnh sản phẩm + ảnh người mẫu mà `products.jsonl` trỏ tới (thẻ sản phẩm, gửi `/tryon`, `PUT /products`) | nhóm AI tạo bằng `python scripts/data/export_product_images.py` rồi gửi (Drive) |
| `~/vton_bench/deco_src/` | nhỏ | thử đồ (code DeCo-VTON) | `git clone https://github.com/Levinna/DeCo-VTON ~/vton_bench/deco_src && git -C ~/vton_bench/deco_src checkout d57a40e` |
| `~/vton_bench/catvton_src/` | nhỏ | thử đồ (detectron2/densepose vendored, AutoMasker) | `git clone https://github.com/Zheng-Chong/CatVTON ~/vton_bench/catvton_src && git -C ~/vton_bench/catvton_src checkout 7818397` |
| `~/vton_bench/cat_ckpt/{DensePose,SCHP}/` | 0,8 GB | thử đồ (tách vùng áo/quần trên ảnh người) | thư mục `DensePose/` và `SCHP/` của HuggingFace repo `zhengchong/CatVTON` |
| `.env` | — | chatbot (`OPENAI_API_KEY`) | chép `.env.example` → `.env`, điền key. KHÔNG commit |

Tải tự động lần chạy đầu (cache HuggingFace, cần mạng): `stabilityai/sd-vae-ft-mse`, scheduler của
`stable-diffusion-v1-5/stable-diffusion-inpainting` (thử đồ); `google/siglip2-so400m-patch14-384` (processor + phần ảnh, tìm kiếm).
**Cấu hình: một file `.env` ở thư mục gốc repo cho cả 3 service** (chép `.env.example` → `.env`; mọi biến kèm giá trị mặc định đã liệt
kê sẵn trong `.env.example`, dòng có `#` là tuỳ chọn). `.env` đè lên biến shell cùng tên. Ví dụ đổi vị trí `~/vton_bench` (`VTON_BENCH`),
đường dẫn model/index (`VTON_UNET`, `SEARCH_MODEL`, `SEARCH_INDEX`), tìm bằng ảnh chạy CPU (`SEARCH_VISION=cpu`).

## 2. Cài đặt

```bash
# Thử đồ (Python 3.10, venv riêng)
python3.10 -m venv ~/vton_bench/.venv_cat
~/vton_bench/.venv_cat/bin/pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
~/vton_bench/.venv_cat/bin/pip install -r services/tryon/requirements.txt

# Tìm kiếm + chatbot (Python 3.12, conda env idvision hoặc venv bất kỳ)
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r services/requirements-search-chatbot.txt
```

## 3. Chạy (mỗi service một terminal)

```bash
# 8001 — thử đồ (chạy TRONG thư mục services/tryon)
cd services/tryon && ~/vton_bench/.venv_cat/bin/uvicorn app:app --host 0.0.0.0 --port 8001
# 8002 — tìm kiếm + gợi ý (thư mục gốc repo)
python -m uvicorn services.search.app:app --host 0.0.0.0 --port 8002
# 8003 — chatbot (thư mục gốc repo; cần 8002 đang chạy + file .env)
python -m uvicorn services.chatbot.app:app --host 0.0.0.0 --port 8003
```

Kiểm tra nhanh cả 3 (chỉ cần `requests`): `python scripts/smoke_test_services.py` → in PASS/FAIL từng endpoint, dùng ảnh mẫu
`services/tryon/samples/`. Chỉ một phần: `--only search,chat`.

## 4. API tóm tắt (chi tiết: docstring trong `app.py`)

| Service | Endpoint | Ghi chú |
|---|---|---|
| 8001 | `POST /tryon` (multipart: `person`, `cloth`, `category`=upper\|lower, tuỳ chọn `kind`, `hem`, `seed`) | trả `image/jpeg`, header `X-Tryon-Seconds`; 400 nếu tham số sai hoặc ảnh không có người / nhiều người (lưới an toàn, không bắt hết — hiện lỗi `detail` cho khách) |
| 8002 | `POST /search/text` `{query, k, category?, gender?}` · `POST /search/image` (multipart `image`, `k`, …) | trả `{model_version, results:[{product_id, score}]}` |
| 8002 | `GET /recommend/similar/{id}?k=` · `GET /recommend/compatible/{id}?k=` | 404 nếu id không có trong index |
| 8002 | `PUT /products/{id}` (multipart `images[]`, `category`, `gender`, …) · `DELETE /products/{id}` | thêm/sửa/xoá sp, idempotent |
| 8003 | `POST /chat` `{session_id, message, cart?, viewing_product_id?}` · `DELETE /chat/{session_id}` | trả `{answer, product_ids, …}`; 503 khi OpenAI lỗi → ẩn chatbot, báo thử lại sau |
| cả 3 | `GET /health` | |

## 5. Quy tắc tích hợp (quan trọng)

1. **Khoá sản phẩm = trường `id` trong `train_data/products.jsonl`** (id của file crawl, duy nhất trên mọi shop; trùng id trong index
   tìm kiếm). File này là dữ liệu sản phẩm của web do nhóm AI dựng (6.116 sp: tên, tên tiếng Việt, giá VND, ảnh, loại, giới tính,
   thông tin thử đồ). Nếu backend dùng id khác: xoá id cũ bằng `DELETE /products/{id}` rồi `PUT` lại, nếu không mỗi sp xuất hiện 2 lần.
2. **Nút "Thử đồ"** chỉ hiện khi `tryon.supported = true`; gửi `category = tryon.category`, `kind = tryon.kind`, `hem = tryon.hem`.
   Đầm KHÔNG hỗ trợ (service trả 400). Gửi ảnh sản phẩm trải phẳng (`images.product[0]`).
3. **Giá, tồn kho, trạng thái bán** không có trong service tìm kiếm → backend lọc trên danh sách trả về (lấy `k` lớn hơn số cần hiện).
4. **Chatbot:** `cart` lấy từ phiên ĐÃ XÁC THỰC của người dùng (không lấy từ client/LLM). Trước khi dựng thẻ sản phẩm từ `product_ids`,
   backend PHẢI kiểm tra lại giá, tồn kho, trạng thái. Chatbot không sửa giỏ hàng, không đặt hàng/thanh toán. Nội dung chính sách, bảng
   size, ghi chú xu hướng: `services/chatbot/data/*.json` (cập nhật xu hướng mỗi mùa).
5. **Lỗi AI không được chặn luồng mua hàng:** gọi service với timeout (thử đồ 60 s, tìm kiếm 5 s, chatbot 30 s); lỗi/timeout → ẩn tính
   năng AI đó, không làm hỏng trang. Thử đồ xử lý lần lượt một yêu cầu (một GPU) → hàng đợi/trạng thái job, lưu ảnh kết quả và xoá ảnh
   sau 24 giờ là phần của backend.
6. **Dữ liệu người dùng:** service thử đồ KHÔNG lưu ảnh (xử lý trong bộ nhớ). Chatbot ghi log từng lượt (gồm câu khách gõ) vào
   `runs/chatbot/chat_log.jsonl` (đổi bằng `CHAT_LOG`) để đánh giá/truy vết; lịch sử phiên chỉ nằm trong RAM.
