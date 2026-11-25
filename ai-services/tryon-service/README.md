# tryon-service

Thử đồ ảo: nhận ảnh người và ảnh sản phẩm, trả về ảnh người đó mặc sản phẩm. Dùng DeCo-VTON (Stable Diffusion 1.5 inpainting,
512×384, 10 bước) với UNet đã fine-tune trên ảnh shop thời trang châu Á. Hỗ trợ áo, quần (dài, short) và chân váy; chưa hỗ trợ đầm.
Cổng mặc định 8001.

## Chuẩn bị

| Thành phần | Đặt ở | Cách lấy |
|---|---|---|
| UNet đã fine-tune (1,7 GB) | `models/tryon-unet/unet/` | Drive của nhóm |
| code DeCo-VTON | `~/vton_bench/deco_src/` | `git clone https://github.com/Levinna/DeCo-VTON ~/vton_bench/deco_src && git -C ~/vton_bench/deco_src checkout d57a40e` |
| code CatVTON (detectron2, densepose) | `~/vton_bench/catvton_src/` | `git init ~/vton_bench/catvton_src && git -C ~/vton_bench/catvton_src fetch --depth 1 https://github.com/Zheng-Chong/CatVTON-Page 7818397f25613beedb3d861a34769f607cfcf3b1 && git -C ~/vton_bench/catvton_src checkout FETCH_HEAD` (repo CatVTON đã đổi tên thành CatVTON-Page, nhánh chính chỉ còn README nên phải lấy theo mã commit) |
| checkpoint DensePose, SCHP (0,8 GB) | `~/vton_bench/cat_ckpt/{DensePose,SCHP}/` | thư mục cùng tên trong HuggingFace repo `zhengchong/CatVTON` |

Gói bàn giao `tryon-unet.zip` chứa thư mục `unet/`, giải nén bằng:

```bash
mkdir -p models/tryon-unet
unzip tryon-unet.zip -d models/tryon-unet
```

Lần chạy đầu tải thêm `stabilityai/sd-vae-ft-mse` và scheduler của `stable-diffusion-v1-5/stable-diffusion-inpainting` (cần mạng).

```bash
python3.10 -m venv .venv
.venv/bin/pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install -r requirements.txt
cp .env.example .env
.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8001
```

Tốn khoảng 4,2 GB VRAM, mỗi ảnh 2–3 s trên RTX 4060 Laptop. Chạy chung với search-service trên GPU 8 GB vẫn vừa (~6,7 GB).
Nếu chậm hẳn (~7 s/ảnh) thường do laptop đang giới hạn công suất GPU: cắm sạc, bật chế độ hiệu năng, tắt game.

## API

**`POST /tryon`** (multipart/form-data)

| Trường | Bắt buộc | Ý nghĩa |
|---|---|---|
| `person` | có | ảnh người (jpg/png/webp), nên chụp rõ một người |
| `cloth` | có | ảnh sản phẩm, tốt nhất là ảnh trải phẳng (ảnh chính của sản phẩm) |
| `product_type` | có | enum của catalog-service: T_SHIRT, SHIRT, POLO, HOODIE, SWEATER, JACKET, JEANS, PANTS, SHORTS, SKIRT |
| `seed` | không | số nguyên, mặc định 42 |

- 200: ảnh `image/jpeg` cùng kích thước ảnh người, header `X-Tryon-Seconds` là thời gian xử lý.
- 400: `product_type` không hỗ trợ (DRESS và các loại khác), ảnh không đọc được, ảnh không có người hoặc có từ 2 người
  (kiểm tra này chỉ là lưới an toàn, không bắt được mọi trường hợp). Chi tiết trong trường `detail`.

**`GET /health`** → `{"ok": true}`

## Ghi chú

- Service không lưu ảnh của khách, mọi thứ xử lý trong bộ nhớ.
- Chỉ một GPU nên yêu cầu được xử lý lần lượt; backend nên đặt timeout ~60 s và ẩn nút thử đồ khi service lỗi.
- Ảnh mẫu để thử nhanh: `samples/person.jpg`, `samples/cloth.jpg`.
