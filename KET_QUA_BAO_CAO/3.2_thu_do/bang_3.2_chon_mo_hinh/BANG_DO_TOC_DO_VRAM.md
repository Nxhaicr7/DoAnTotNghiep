# Bảng đo tốc độ + VRAM + chất lượng — máy triển khai RTX 4060 Laptop 8 GB (12–13/10/2026)

Cách đo: model nạp sẵn, batch 1, bf16, 1 lần khởi động trước khi đo; thời gian = trung bình giây/ảnh, tách **tiền xử lý**
(tạo mask/pose từ ảnh người) và **sinh ảnh**; VRAM = `torch.cuda.max_memory_allocated` / `max_memory_reserved` trong cả lượt
(gồm model tiền xử lý). Chất lượng = LPIPS↓ so với ảnh gốc DressCode (paired, 20 cặp/loại), mọi ảnh thu về 384×512 để so ngang
1024 với 512. Script: `scripts/bench/` + `~/vton_bench/e2e_*.py`, chi tiết theo loại đồ: `e2e_summary.md`.

## 1. Ảnh DressCode (60 cặp: 20 áo / 20 quần-chân váy / 20 đầm)

| Cấu hình | Tổng (s) | Tiền xử lý | Sinh ảnh | VRAM alloc / reserved (GB) | LPIPS áo | LPIPS quần | LPIPS đầm |
|---|---|---|---|---|---|---|---|
| CatVTON 512×384, 10 bước | **2,02** | 0,24 | 1,78 | 3,92 / 6,86 | 0,091 | 0,122 | 0,184 |
| **DeCo-VTON 512×384, 10 bước** | **2,39** | 0,24* | 2,15 | 2,60* / 4,79 | **0,052** | **0,072** | **0,107** |
| CatVTON 512×384, 20 bước | 3,56 | 0,24 | 3,32 | 3,92 / 6,86 | 0,090 | 0,119 | 0,164 |
| DeCo-VTON 512×384, 20 bước | 4,05 | 0,24* | 3,81 | 2,60* / 4,79 | 0,052 | 0,072 | 0,100 |
| Mobile-VTON 1024×768, 8 bước (chỉ áo) | 5,97 | 0 (không mask) | 5,97 | 5,30 / 5,58 | **0,032** | – | – |
| Mobile-VTON 1024×768, 14 bước (chỉ áo) | 10,03 | 0 | 10,03 | 5,30 / 5,58 | 0,032 | – | – |
| FastFit 1024×768, 10 bước | 10,05 | 0,97 | 9,08 | 5,91 / 6,34 | 0,043 | 0,069 | 0,123 |
| CatVTON 1024×768, 10 bước | 10,89 | 0,43 | 10,46 | 4,64 / 6,86 | 0,068 | 0,098 | 0,182 |
| DeCo-VTON 1024×768, 10 bước | 13,10 | 0,41* | 12,69 | 4,66* / 6,24 | 0,042 | 0,060 | 0,109 |
| FastFit 1024×768, 20 bước | 18,04 | 1,10 | 16,93 | 5,91 / 6,34 | 0,043 | 0,064 | 0,115 |
| Mobile-VTON 1024×768, 28 bước (mặc định, chỉ áo) | 19,05 | 0 | 19,05 | 5,30 / 5,58 | 0,034 | – | – |
| CatVTON 1024×768, 20 bước | 19,07 | 0,41 | 18,66 | 4,64 / 6,86 | 0,059 | 0,085 | 0,143 |
| DeCo-VTON 1024×768, 20 bước | 22,71 | 0,41* | 22,31 | 4,66* / 6,24 | 0,042 | 0,057 | 0,092 |

\* DeCo-VTON dùng mask của bộ tạo mask CatVTON (cùng thuật toán) → thời gian tiền xử lý lấy từ CatVTON; VRAM đo của DeCo
**chưa gồm** bộ tạo mask (~1,3 GB, = CatVTON alloc − phần UNet) → khi triển khai thật DeCo 512 ≈ **3,9 GB alloc**.

## 2. Ảnh đời thường (150 ảnh Tstars + VTONQA: 50 áo / 50 quần-chân váy / 50 đầm) — cấu hình nhanh

| Cấu hình | Ảnh chạy được | Tiền xử lý | Sinh ảnh | Tổng (s) | VRAM alloc / reserved (GB) |
|---|---|---|---|---|---|
| CatVTON 512×384, 10 bước | 150/150 | 0,47 | 1,65 | **2,12** | 3,92 / 4,55 |
| DeCo-VTON 512×384, 10 bước | 150/150 | 0,47* | 1,91 | **2,38** | 2,60* / 3,04 |
| Mobile-VTON 1024×768, 8 bước (chỉ áo) | 50/50 | 0 | 6,16 | 6,16 | 5,30 / 5,58 |
| FastFit 1024×768, 10 bước | 150/150 | 1,15 | 8,49 | 9,64 | 5,91 / **7,79** (sát trần 8 GB) |

Chất lượng ảnh đời thường: chấm mù 3 lượt (14/10), tỉ lệ "dùng được" theo đa số: DeCo 72% (áo 86 / quần 62 / đầm 68) · FastFit 43% · CatVTON 19% · Mobile 12% (chỉ áo) — (`results/blind_v2/`, gói offline `results/blind_v2_zip/ChamMu_ThuDo.zip`).

## 3. Đã loại / không chạy được trên 8 GB

| Model | Kết quả |
|---|---|
| FASHN v1.5 (576×864, chạy thử 4 mẫu) | 10 bước 13,9 s · 20 bước 27,7 s · 30 bước 41,5 s; 3,17 / 5,46 GB → quá chậm |
| IDM-VTON | cần 16,4 GB → không chạy được trên 8 GB (tham khảo H100: 4,46 s/ảnh @30 bước) |
| FLUX.2-klein-9B, FireRed, JCo-MVTON, RefTon, Qwen-Image-Edit | 20–40+ GB → không chạy được |

## Nhận định

- Mục tiêu "vài giây" trên 8 GB: chỉ các cấu hình **512×384** đạt (~2–4 s). Ở 1024×768 mọi model ≥ 6 s.
- **DeCo-VTON 512×384, 10 bước** (2,4 s, ~3,9 GB kể cả tạo mask) có chất lượng DressCode tốt nhất trong nhóm nhanh, hơn hẳn
  CatVTON cùng tốc độ; ở đầm còn tốt hơn FastFit 1024.
- **Mobile-VTON 8 bước**: tốt nhất ở áo (LPIPS 0,032) nhưng 6 s và chỉ có áo.
- Lên 20 bước gần như không cải thiện DeCo/FastFit → giữ 10 bước.
