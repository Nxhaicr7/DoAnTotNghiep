# Code phần AI — bản gom để mở khi bảo vệ

**Đây là BẢN SAO để đọc** (chép ngày 22/12/2026), không chạy từ thư mục này (đường dẫn import sẽ hỏng).
File chạy thật nằm ở chỗ cũ, ghi ở cột "Gốc". Không sửa ở đây.
Số trước tên file = thứ tự trong quy trình. Tên VIẾT HOA = file quan trọng nhất, phải nắm.
File `web_*` = code đang chạy trên website (lấy từ repo `fashion_store`).

---

## 1. Thử đồ ảo (`1_thu_do/`)

Quy trình: **thu thập ảnh → tách + ghép cặp → lọc 3 lần → chuẩn bị ảnh 512×384 → chọn tập cân bằng → train → trộn trọng số → đánh giá → chạy trên web**

### a) Dữ liệu (ra 5.919 cặp ảnh)
| File | Làm gì | Gốc |
|---|---|---|
| 01_thu_thap_anh_musinsa.py | Tải ảnh sản phẩm + ảnh người mẫu từ Musinsa (Hàn). Các shop khác dùng script cùng kiểu (29CM, shop VN ở `2_tim_kiem/01`). | scripts/data/crawl_musinsa.py |
| 02_tach_anh_nguoi_va_do_ghep_cap.py | **Lọc lần 1 + ghép cặp.** Keypoint R-CNN tìm người: thấy đủ khớp (vai, hông, gối tuỳ loại đồ) + quay mặt trước → ảnh người mặc. Không có người → tách nền theo màu viền: ảnh đồ trải phẳng hoặc ảnh cận. Ghép mỗi ảnh người với ảnh đồ có **màu trung bình gần nhất** (để đúng màu). | scripts/data/classify_worn_flat.py |
| 03_loc_lan2_keypoint.py | **Lọc lần 2**: bỏ ảnh "đồ" mà thật ra có người, ảnh 2 người, ảnh quá nhỏ, đồ bị cắt mép (hàm `reason`, dòng 55). | scripts/data/filter_pairs.py |
| 04_loc_lan3_siglip_tinh_xac_suat.py | **Lọc lần 3**: hỏi SigLIP "ảnh này là đồ trải phẳng / nhiều món / cận vải / người mặc?" (zero-shot, không train). | scripts/data/classify_siglip.py |
| 05_loc_lan3_siglip_ap_nguong.py | Áp ngưỡng cho kết quả file 04 (ngưỡng chọn bằng cách xem ảnh bằng mắt). | scripts/data/apply_siglip_filter.py |
| 06_gop_cac_nguon_gan_loai_do.py | Gộp mọi shop, gán loại: áo / quần–chân váy / đầm, tay cộc/dài. | scripts/data/merge_pairs.py |
| 07_do_da_tay_chan.py | Đo tỉ lệ da lộ ở tay/chân bằng DensePose + SCHP. Dùng 2 việc: lọc cặp sai (áo cộc mà tay bị che) và đếm lỗi trên ảnh sinh ra (file 15). | scripts/data/body_coverage.py |
| 08_tien_xu_ly_anh_tao_mask.py | Cắt ảnh người 3:4 → 384×512, đệm ảnh đồ nền trắng, tạo mask bằng AutoMasker. **Giống hệt tiền xử lý trên web** → không lệch giữa train và chạy thật. | scripts/train/prep_deco_data.py |
| 09_chon_tap_train_can_bang.py | Cân bằng nam/nữ, giới hạn Aristino (ảnh na ná nhau), bỏ ảnh cận. | scripts/train/select_balanced.py |

### b) Huấn luyện
| File | Làm gì | Gốc |
|---|---|---|
| **10_HUAN_LUYEN_deco.py** | Code train tự viết (tác giả DeCo-VTON không phát hành). Xem bảng "dòng quan trọng" bên dưới. | scripts/train/train_deco.py |
| 11_lenh_chay_train_tren_vast.sh | Lệnh cài môi trường + chạy train trên máy GPU thuê (Vast.ai). ft3 = thêm thư mục DressCode vào `DATA`. | scripts/vast/train_deco.sh |
| 12_kiem_tra_code_train_dung.py | Kiểm code train viết lại có đúng không: cho checkpoint gốc chạy qua, loss trên DressCode thấp hơn (0,027 vs 0,047) → cách ghép đầu vào khớp. | scripts/train/check_forward.py |
| **13_TRON_TRONG_SO_wise_ft.py** | WiSE-FT, chỉ 20 dòng. Dòng 16–17: `W = W_gốc + α·(W_ft − W_gốc)`, α = 0,7 → DeCo-FT. | scripts/train/merge_wise.py |

**Dòng quan trọng trong 10_HUAN_LUYEN_deco.py**
| Dòng | Nội dung | Nói với hội đồng |
|---|---|---|
| 62–72 | Đọc 1 mẫu: ảnh người, ảnh đồ, mask (+ tăng cường mask theo dáng) | |
| 128–130 | Mã hoá ảnh qua VAE; `zm` = ảnh người đã che vùng đồ | Làm việc trong không gian ẩn cho nhẹ |
| 133–137 | Chọn bước t ngẫu nhiên, **thêm nhiễu** vào ảnh người và ảnh đồ | Quá trình thuận của diffusion |
| 138 | 10% mẫu bỏ ảnh đồ | Để dùng được CFG khi chạy (hệ số 2,5) |
| 145 | Ghép **9 kênh** (ảnh người xếp trên, ảnh đồ xếp dưới): [ảnh nhiễu \| mask \| ảnh bị che + ảnh đồ] | Đầu vào UNet inpainting |
| 147 | `[:, :, :h]` chỉ lấy nửa trên (nửa người) | **Loss chỉ tính trên phần người**, không tính phần đồ (ý chính của DeCo) |
| 150–154 | DREAM λ = 10 | Kỹ thuật của bài báo, giúp train ít bước hơn |
| 156 | Loss = MSE giữa nhiễu dự đoán và nhiễu thật | Model học "đoán nhiễu để khử" |
| 159–160 | Cắt gradient 1, AdamW lr 1e-5 | |

### c) Đánh giá
| File | Làm gì | Số trong quyển | Gốc |
|---|---|---|---|
| 14_danh_gia_ssim_lpips_dresscode.sh | SSIM/LPIPS trên 300 cặp DressCode bằng code đánh giá chính thức của tác giả | Bảng 3.4 | scripts/tryon_eval/dc_eval_local.sh |
| 15_dem_2_loi_tu_dong.py | Đếm tự động: áo cộc mà còn tay dài (x/21), quần dài mà ra chân trần (x/14) | Mục 3.2.8 c | scripts/tryon_eval/gate_metrics.py |
| 16_chon_142_mau_cham_mu.py | Chọn 142 mẫu chấm mù cuối **bằng luật tự động, chốt trước khi sinh ảnh** (cùng giới tính, đứng thẳng, không trẻ em…) | Mục 3.2.8 d | scripts/data/make_final_blind.py |
| 17_sinh_anh_cham_mu.py | Sinh ảnh gốc vs DeCo-FT, đi đúng đường của web, cùng seed 42 → hai bên chỉ khác checkpoint | Bảng 3.5 | scripts/tryon_eval/run_final_blind.py |
| 18_cham_khao_sat_109_nguoi.py | Chấm Google Form: luật loại phiếu, % lượt chọn, thắng/thua theo cặp | Bảng 3.6, 3.7 | scripts/tryon_eval/score_survey.py |

### d) Chạy trên web
| File | Làm gì |
|---|---|
| **web_1_tryon_xu_ly_5_buoc.py** | 5 bước của slide 13: `crop_box` dòng 47 (cắt 3:4) · `count_people` dòng 77 (đếm người) · dòng 97–99 (tạo mask) · dòng 107 (sinh ảnh 10 bước) · `paste_back` dòng 117 (dán lại, giữ mặt/tay/nền) |
| web_2_mask_theo_dang_quan_dai.py | Quần dài: kéo mask xuống tới mắt cá chân theo DensePose (sửa lỗi người mặc short thử quần dài) |
| web_3_api_thu_do.py | API `/tryon`: từ chối đầm và loại không hỗ trợ (dòng 38–39), từ chối ảnh 0 hoặc nhiều người, quần dài thì bật mask theo dáng |

---

## 2. Tìm kiếm và gợi ý (`2_tim_kiem/`)

Quy trình: **thu thập shop VN → tạo bộ đánh giá (chốt trước) → tạo dữ liệu train song ngữ → train LoRA phần chữ → đánh giá → nạp vector vào pgvector → chạy trên web**

| File | Làm gì | Gốc |
|---|---|---|
| 01_thu_thap_shop_viet_nam.py | Tải sản phẩm shop VN (Haravan/Shopify) qua API công khai | scripts/data/crawl_haravan.py |
| 02_tao_bo_danh_gia_tieng_viet.py | Bộ đánh giá 2.476 sản phẩm của 7 shop: q_short = tên đã làm sạch, q_long = tên + mô tả. **Không dùng để train** | scripts/data/make_vn_retrieval_eval.py |
| 03_dich_mo_ta_hm_sang_tieng_viet.py | Dịch máy (VinAI Translate) mô tả H&M sang tiếng Việt; chiều ngược lại dùng cho phương án "dịch rồi tìm" (27,1%) | scripts/data/translate_mt.py |
| 04_tao_du_lieu_train_song_ngu.py | Dữ liệu train: H&M (Anh + Việt) + 16 shop VN **khác** shop trong bộ đánh giá | scripts/data/make_siglip_train.py |
| **05_HUAN_LUYEN_siglip_lora.py** | Train. Xem bảng dưới | scripts/train/siglip_text_lora.py |
| 06_danh_gia_R@K_tieng_viet.py | Tính R@1/5/10 trên bộ 2.476 sản phẩm | scripts/siglip_vn_eval.py |
| 07_danh_gia_tim_bang_anh.py | Tìm bằng ảnh: ảnh người mẫu → ảnh trải phẳng, R@10 69,7% | scripts/siglip_image_search_eval.py |
| 08_dung_index_vector_anh.py | Gom vector ảnh catalog đã tính sẵn thành file index | scripts/build_search_index.py |
| web_1_nap_vector_vao_pgvector.py | Nạp vector + thông tin sản phẩm vào PostgreSQL/pgvector (chạy 1 lần) | fashion_store/ai-services/search-service/seed_db.py |
| **web_2_api_tim_kiem_ma_hoa.py** | API: `encode_text` dòng 77 (chữ thường, đệm 64 token **giống lúc train**) · `search_text` 131 · `search_image` 141 · `recommend` 150 (tương tự / phối cùng) | fashion_store/.../app.py |
| web_3_truy_van_pgvector.py | Câu SQL tìm kiếm: dòng 98 `<=>` = khoảng cách cosine của pgvector, lọc loại/giới tính/giá ngay trong SQL | fashion_store/.../ai_store.py |

**Dòng quan trọng trong 05_HUAN_LUYEN_siglip_lora.py**
| Dòng | Nội dung | Nói với hội đồng |
|---|---|---|
| 35–48 | Mã hoá ảnh **một lần** rồi lưu cache | Phần ảnh khoá nên không cần tính lại |
| 91 | Đưa phần ảnh ra khỏi GPU | Nhờ vậy train được trên 8 GB |
| 94–95 | LoRA r = 16 chỉ gắn vào bộ mã hoá **chữ** | Ít tham số → ít bộ nhớ |
| 118 | Mỗi ảnh chọn ngẫu nhiên 1 câu (Anh hoặc Việt) | Song ngữ |
| 120 | Cặp dương = **cùng sản phẩm**, còn lại là âm | Tránh coi 2 ảnh cùng sản phẩm là cặp sai |
| 121 | Sigmoid loss của SigLIP | Mỗi cặp là bài toán khớp / không khớp riêng |
| 126–128 | Chọn epoch tốt nhất theo R@10 trên **shop kiểm định riêng**, không phải bộ đánh giá | Tránh chọn theo bộ chấm điểm |
| 131–135 | Gộp LoRA vào model → `merged` (model dùng trên web) | |

---

## Không gom vào đây
- Chatbot: không train, code ở `fashion_store/ai-services/chatbot-service/` (`app.py`, `tools.py`); đánh giá ở `scripts/chatbot_eval/eval_chatbot.py`.
- Script so 4 mô hình (`scripts/bench/`, `scripts/vast/wild_*.py`), crawl 29CM/Canifa, script vẽ hình báo cáo: ít khi bị hỏi.
