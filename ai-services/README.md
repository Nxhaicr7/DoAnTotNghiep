# 3 service AI

Mỗi thư mục là một service độc lập (code, `requirements.txt`, `.env.example`, `Dockerfile`, `README.md` riêng), cùng cấu trúc với
`ai-services/` của repo backend nên chép qua lại nguyên thư mục:

| Thư mục | Cổng | Python | GPU |
|---|---|---|---|
| `tryon-service/` | 8001 | 3.10 | ~4,2 GB |
| `search-service/` | 8002 | 3.12 | ~2,4 GB |
| `chatbot-service/` | 8003 | 3.10+ | không (gọi OpenAI) |

Cách cài, file cần lấy thêm (model, index, dữ liệu sản phẩm) và API của từng service: xem `README.md` trong thư mục đó.
Mỗi service đọc `.env` trong chính thư mục của nó; chạy bằng `uvicorn app:app` ngay trong thư mục service.

Máy nhóm AI (repo này):
```bash
cd ai-services/tryon-service   && ~/vton_bench/.venv_cat/bin/uvicorn app:app --host 0.0.0.0 --port 8001
cd ai-services/search-service  && ~/miniconda3/envs/idvision/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8002
cd ai-services/chatbot-service && ~/miniconda3/envs/idvision/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8003
```
Kiểm tra nhanh cả 3: `python scripts/smoke_test_services.py` (chỉ cần `requests`; `--only search,chat` để chạy một phần).

### Chạy bằng Docker

Cần Docker Compose và NVIDIA Container Toolkit (tryon, search dùng GPU). Code nằm trong image, còn model/dữ liệu lớn mount từ máy:
đặt đúng chỗ mặc định theo README từng service, hoặc ghi đường dẫn thật vào `.env` cạnh `docker-compose.yml` (mẫu `.env.example`).
Chatbot lấy `OPENAI_API_KEY`, `CHAT_MODEL` từ `chatbot-service/.env`.

```bash
cd ai-services
docker compose up -d --build                   # cả 3 service
docker compose up -d --build chatbot-service   # một service (kéo theo search-service)
```

- Cổng chỉ mở ở `127.0.0.1` và `172.17.0.1` (docker0): máy này gọi `localhost:800x`, container backend gọi
  `host.docker.internal:800x` như khi chạy trực tiếp. Không mở ra LAN vì Docker bỏ qua ufw mà service không có xác thực.
- Dung lượng image: chatbot ~0,26 GB; tryon, search mỗi image vài GB (torch + thư viện CUDA). Build cần trống
  khoảng 2–3 lần dung lượng image ở ổ chứa Docker (`/var/lib/docker`, và `/var/lib/containerd` nếu Docker dùng containerd snapshotter).
Script đánh giá nằm ở `scripts/` (`tryon_eval/`, `chatbot_eval/`, `check_search_api.py`), không thuộc service.

## 1. Quy tắc tích hợp

1. **Khoá sản phẩm = `product.id` của catalog-service = trường `id` trong `train_data/products.jsonl`.** Seed ở mục 2 nạp đúng id
   này, nên service AI và catalog dùng chung id, không cần bảng đối chiếu. Sản phẩm tạo MỚI trong catalog (id UUID) → gọi
   `PUT /products/{id}` để có trong tìm kiếm; xoá/ngừng bán → `DELETE /products/{id}`. 38 sp demo cũ (`prod-01`…) chưa có trong
   index tìm kiếm: PUT chúng (ảnh Unsplash, không phải ảnh trải phẳng) hoặc ẩn đi.
2. **Dùng thẳng enum của catalog-service**, không cần bảng dịch: `product_type` (ProductType) và `gender` (MEN/WOMEN/UNISEX/KIDS).
   **Nút "Thử đồ"** chỉ hiện với T_SHIRT, SHIRT, POLO, HOODIE, SWEATER, JACKET, JEANS, PANTS, SHORTS, SKIRT; gửi `product_type`
   của sản phẩm. DRESS và loại khác → 400. Gửi ảnh chính của sản phẩm (`product_image` có `is_primary = true` = ảnh trải phẳng).
3. **Giá, tồn kho, trạng thái bán** không có trong service tìm kiếm → backend lọc trên danh sách trả về (lấy `k` lớn hơn số cần hiện).
4. **Chatbot:** `cart` lấy từ phiên ĐÃ XÁC THỰC của người dùng (không lấy từ client/LLM). Trước khi dựng thẻ sản phẩm từ `product_ids`,
   backend PHẢI kiểm tra lại giá, tồn kho, trạng thái. Chatbot không sửa giỏ hàng, không đặt hàng/thanh toán. Nội dung chính sách, bảng
   size, ghi chú xu hướng: `chatbot-service/data/*.json` (cập nhật xu hướng mỗi mùa). Bảng size của chatbot = 4 bảng `sc-ai-*` nạp
   vào catalog ở mục 2 → API gợi ý size của catalog và chatbot dùng cùng một bảng size (cách tra có thể khác nhau ở ranh giới).
5. **Lỗi AI không được chặn luồng mua hàng:** gọi service với timeout (thử đồ 60 s, tìm kiếm 5 s, chatbot 30 s); lỗi/timeout → ẩn tính
   năng AI đó, không làm hỏng trang. Thử đồ xử lý lần lượt một yêu cầu (một GPU) → hàng đợi/trạng thái job, lưu ảnh kết quả và xoá ảnh
   sau 24 giờ là phần của backend.
6. **Dữ liệu người dùng:** service thử đồ KHÔNG lưu ảnh (xử lý trong bộ nhớ). Chatbot ghi log từng lượt (gồm câu khách gõ) vào
   `logs/chat_log.jsonl` của chatbot (đổi bằng `CHAT_LOG`) để đánh giá/truy vết; lịch sử phiên chỉ nằm trong RAM.

## 2. Nạp 6.020 sản phẩm vào catalog-service (đã chốt: catalog dùng dữ liệu sản phẩm của nhóm AI)

```bash
python3 scripts/data/export_catalog_seed.py          # → train_data/catalog_seed_ai.sql (12 MB)
# sau seed gốc 02-catalog-seed.sql (dùng lại danh mục cat-* và size-* của nó); chạy lại nhiều lần an toàn,
# metadata/ảnh sản phẩm được cập nhật và liên kết danh mục AI được dựng lại
docker compose exec -T catalog-postgres psql -U root -d catalog_database < catalog_seed_ai.sql
# ảnh: giải nén product_images.zip vào một thư mục TRỐNG (đừng chạy ở gốc repo AI — ở đó Asia_shops/ là cả bộ crawl) rồi chép lên
# MinIO đúng tiền tố mà product_image.url trỏ tới, mở quyền đọc công khai
mkdir anh && unzip -q product_images.zip -d anh
mc alias set local http://localhost:9000 minioadmin minioadmin
mc mirror anh local/fashion-media/ai-products
mc anonymous set download local/fashion-media/ai-products
```

Seed gồm: 6.020 sp (PUBLISHED, `product_type`, `gender` MEN/WOMEN, giá VND, 821 thương hiệu, 16.504 ảnh — ảnh trải phẳng là ảnh
chính, tiếp theo là ảnh người mẫu), 25.799 biến thể theo size + tồn kho, 4 bảng size chung; 96 sp có ảnh dataset lỗi
(`data/catalog_hidden_2026-12-03.json`) không đưa lên web, nếu DB đã có thì chuyển ARCHIVED. Size, tồn kho (30–120/size), khối lượng gói
hàng là số TỰ ĐẶT cho demo (dữ liệu crawl không có). Đã kiểm: nạp vào Postgres 16 sau migration V1–V40 + seed gốc → không lỗi ràng buộc.
Đổi địa chỉ ảnh: `--image-base`.
**CHƯA kiểm phía Java** (nhóm AI chưa chạy catalog-service trên DB này) — sau khi nạp, backend kiểm: `GET /api/v1/products` và trang chi
tiết một sp AI (vd id `1033853`); chọn size + thêm giỏ + đặt hàng (rủi ro nhất: biến thể của seed này có `color = NULL`,
`option_signature = 'SIZE:size-s'`, khác seed gốc luôn có `COLOR:…|SIZE:…`); `GET /api/v1/products/1033853/size-recommendation?heightCm=170&weightKg=65`.

## 3. Việc cần làm phía backend (theo mẫu `docs/api-requests.md`)

### Route gateway tới 3 service AI
- Người yêu cầu: nhóm AI · 2026-11-10
- Cần: gateway thêm route `/api/v1/ai/tryon/**` → `http://host.docker.internal:8001`, `/api/v1/ai/search/**` → `:8002`,
  `/api/v1/ai/chat/**` → `:8003` (StripPrefix; container cần `extra_hosts: ["host.docker.internal:host-gateway"]`). Timeout thử đồ 60 s.
  Service AI không có xác thực → chỉ cho đi qua gateway, không mở cổng ra ngoài.
- Lý do: service AI chạy trực tiếp trên máy có GPU, không nằm trong docker compose.
- Trạng thái: open

### Đồng bộ index tìm kiếm khi sửa sản phẩm
- Người yêu cầu: nhóm AI · 2026-11-10
- Cần: catalog-service gọi `PUT http://<search>/products/{id}` (multipart: ảnh chính, `product_type`, `gender`, `name`, `brand`) khi
  publish/sửa ảnh sản phẩm, `DELETE /products/{id}` khi xoá/ngừng bán. Lỗi gọi AI chỉ ghi log, không chặn lưu sản phẩm.
- Lý do: catalog chưa phát event `product.*`; gọi HTTP trực tiếp đơn giản hơn thêm consumer RabbitMQ bên Python.
- Trạng thái: open

### Endpoint chat có giỏ hàng thật
- Người yêu cầu: nhóm AI · 2026-11-10
- Cần: `POST /api/v1/chat` (order-service hoặc storefront-bff): lấy giỏ hàng của user đang đăng nhập, gửi
  `{session_id, message, cart:[{product_id, quantity, size}], viewing_product_id}` sang chatbot; trước khi trả `product_ids` cho
  frontend thì kiểm lại giá/tồn kho/trạng thái; chatbot trả 503 → ẩn khung chat.
- Lý do: chatbot không được nhận giỏ hàng từ trình duyệt (khách sửa được).
- Trạng thái: open

### Tìm kiếm AI cho ô tìm kiếm storefront
- Người yêu cầu: nhóm AI · 2026-11-10
- Cần: ô tìm kiếm gọi `POST /search/text {query, k, product_type?, gender?}` rồi lấy chi tiết sp theo danh sách id (giữ thứ tự điểm,
  bỏ sp không bán); thêm tìm bằng ảnh (`POST /search/image`) và 2 khối "Sản phẩm tương tự" / "Phối cùng" ở trang chi tiết
  (`GET /recommend/similar|compatible/{id}`). Kết quả AI trả JSON thô, backend bọc vào `ApiResponse`.
- Lý do: tìm kiếm hiện tại là `LIKE` trên tên, không hiểu mô tả kiểu "áo len cổ lọ màu kem".
- Trạng thái: open
