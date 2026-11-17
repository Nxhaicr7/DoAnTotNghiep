# search-service

Tìm sản phẩm bằng câu mô tả (tiếng Việt hoặc tiếng Anh) hoặc bằng ảnh, gợi ý sản phẩm tương tự và đồ phối kèm.
Dùng SigLIP2 so400m, phần mã hoá chữ được fine-tune thêm trên dữ liệu song ngữ. Cổng mặc định 8002.

## Chuẩn bị

| File | Đặt ở | Ghi chú |
|---|---|---|
| model (thư mục `merged`, 4,3 GB) | `models/siglip2-bilingual/` | lấy từ Drive của nhóm |
| index (16 MB) | `data/search_index.pt` | lấy từ Drive, hoặc dựng bằng `scripts/build_search_index.py` bên repo AI |

Gói bàn giao `siglip2-bilingual.zip` chứa trực tiếp các file model, giải nén bằng:

```bash
mkdir -p models/siglip2-bilingual
unzip siglip2-bilingual.zip -d models/siglip2-bilingual
```

Lần chạy đầu sẽ tải processor `google/siglip2-so400m-patch14-384` từ HuggingFace (cần mạng).

```bash
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
cp .env.example .env
uvicorn app:app --host 0.0.0.0 --port 8002
```

Tốn khoảng 2,4 GB VRAM (1,6 GB nếu `SEARCH_VISION=cpu`). Tìm bằng chữ khoảng 10 ms, bằng ảnh 55–95 ms (RTX 4060 Laptop).

## API

`product_type` và `gender` dùng đúng enum của catalog-service.

| Endpoint | Vào | Ra |
|---|---|---|
| `POST /search/text` | JSON `{query, k=20, product_type?, gender?}` | `{model_version, results: [{product_id, score}]}` |
| `POST /search/image` | multipart: `image`, `k`, `product_type?`, `gender?` | như trên |
| `GET /recommend/similar/{id}?k=10` | | sản phẩm cùng nhóm, cùng giới tính, đã bỏ chính nó và các bản khác màu |
| `GET /recommend/compatible/{id}?k=10` | | áo thì gợi ý quần/chân váy và ngược lại; đầm trả danh sách rỗng |
| `PUT /products/{id}` | multipart: `images` (1..n), `product_type`, `gender`, `name`, `brand` | thêm hoặc thay toàn bộ ảnh của sản phẩm, lưu index |
| `DELETE /products/{id}` | | xoá khỏi index (không có cũng trả 200) |
| `GET /health` | | `{ok, model_version, products}` |

- Kết quả xếp theo điểm giảm dần, mỗi sản phẩm một lần. `k` tối đa 10.000.
- `gender=MEN` vẫn giữ sản phẩm UNISEX. Bộ lọc `category` (upper/lower/dress/other) dành cho chatbot.
- Service không biết giá, tồn kho: backend lọc trên danh sách trả về, nên lấy `k` lớn hơn số cần hiển thị.
- `PUT` nên gửi ảnh sản phẩm trải phẳng (ảnh catalog cũng là ảnh trải phẳng).
- 404 khi `id` không có trong index, 400 khi tham số sai.
