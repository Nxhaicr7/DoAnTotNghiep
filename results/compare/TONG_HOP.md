# Tổng hợp chỉ số — so sánh 3 model

_Tự sinh bởi `scripts/data/summarize_compare.py`. ↑ = càng cao càng tốt, ↓ = càng thấp càng tốt. **In đậm** = tốt nhất trong cột. Chỉ số chính: LPIPS. KID bỏ (âm do ít ảnh)._

## A. DressCode (có ảnh đáp án, 100 cặp/loại, 1024×768)

| Model | Áo SSIM↑ | Áo LPIPS↓ | Áo FID↓ | Quần/chân váy SSIM↑ | Quần/chân váy LPIPS↓ | Quần/chân váy FID↓ | Đầm SSIM↑ | Đầm LPIPS↓ | Đầm FID↓ | FID↓ cả 300 ảnh |
|---|---|---|---|---|---|---|---|---|---|---|
| IDM-VTON | 0.9313 | **0.0488** | **28.56** | 0.9113 | **0.0589** | **27.66** | **0.8806** | **0.0901** | **34.06** | **21.82** |
| CatVTON-mix | 0.9215 | 0.0640 | 35.55 | 0.8977 | 0.0832 | 35.81 | 0.8597 | 0.1272 | 42.78 | 26.94 |
| FastFit-SR | **0.9326** | 0.0623 | 32.46 | **0.9203** | 0.0713 | 30.35 | 0.8578 | 0.1283 | 39.32 | 23.67 |

### Tỉ lệ ảnh thắng theo LPIPS (so từng cặp ảnh cùng đầu vào)

| So sánh | Áo | Quần/chân váy | Đầm |
|---|---|---|---|
| IDM-VTON tốt hơn CatVTON-mix | 97% | 98% | 96% |
| IDM-VTON tốt hơn FastFit-SR | 82% | 77% | 93% |
| CatVTON-mix tốt hơn FastFit-SR | 49% | 28% | 61% |

## B. Ảnh đời thường (không có đáp án → chất lượng xem phần chấm mù)

| Model | Ảnh sinh được | Lỗi tiền xử lý | Giây/ảnh (trung vị, chạy SONG SONG 3 model — không phải tốc độ thật) |
|---|---|---|---|
| IDM-VTON | 150/150 | 0 | 24.2 |
| CatVTON-mix | 150/150 | 0 | 18.3 |
| FastFit-SR | 150/150 | 0 | 19.0 |

## B. Chấm mù

Chưa có. Chấm xong: `python3 scripts/data/make_blind_sheet.py --score results/compare/blind/ratings.csv --out results/compare/blind`.
