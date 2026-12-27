# Kết quả phần AI trong báo cáo — mỗi hình, mỗi bảng lấy từ đâu

Khớp với bản báo cáo `DATN-Hệ thống TMĐT tích hợp AI thử đồ.pdf` ngày 04/12/2026 (139 trang) ở thư mục gốc repo.
Đánh số Hình/Bảng theo bản PDF này.

- Thư mục này chứa **bản sao** các file nhỏ đứng sau từng số liệu. File gốc vẫn ở chỗ cũ (`results/`, `runs/`, `train_data/`), đừng xoá.
- Các thư mục ảnh lớn (hàng trăm MB) **không chép**, chỉ ghi đường dẫn.
- Mọi lệnh chạy ở **thư mục gốc repo**.
- `kiem_tra_so_lieu.py`: tính lại Bảng 3.2, 3.3, 3.7 từ file kết quả (không chạy model, vài giây). Ba bảng này không có script tính
  điểm riêng trong repo.
- Cột "Đã kiểm" = đã tính lại từ file và ra đúng số trong PDF (kiểm ngày 04/12).

```
hinh_trong_bao_cao/     ảnh trích thẳng từ PDF (đúng ảnh hội đồng thấy)
3.2_thu_do/             Bảng 3.2–3.5, kiểm tra code train, hai lỗi đặc trưng
3.3_tim_kiem/           Bảng 3.6–3.8, NDCG
3.5_chatbot/            Bảng 3.10, lần chạy 1, kiểm tra độ bền, bộ kịch bản
kiem_tra_so_lieu.py
```

## 1. Hình

| Hình | File trong thư mục này | Dữ liệu gốc |
|---|---|---|
| 3.1 Quy trình thử đồ | `hinh_trong_bao_cao/Hinh_3.1_quy_trinh_thu_do.png` | Sơ đồ vẽ trong Google Doc, không có file nguồn trong repo |
| 3.2 Cặp ảnh train | `hinh_trong_bao_cao/Hinh_3.2_cap_anh_train.png` | Ảnh cặp trong `train_data/deco512/` (ảnh ghép không lưu trong repo; ảnh tương tự của báo cáo tuần: `3.2_thu_do/bang_3.3_du_lieu_train/hinh1_cap_du_lieu.jpg`) |
| 3.3 Ví dụ thử áo / quần dài / chân váy | `hinh_trong_bao_cao/Hinh_3.3_vi_du_thu_do.png` | Ảnh sinh: `results/final_blind/out/`, điểm "3/3": `3.2_thu_do/bang_3.5_cham_mu_cuoi/ratings/` |
| 3.4 Ca cải thiện và ca cả hai hỏng | `hinh_trong_bao_cao/Hinh_3.4_cai_thien_va_hong.png` | Như Hình 3.3 |
| 3.5 Quy trình tìm kiếm | `hinh_trong_bao_cao/Hinh_3.5_quy_trinh_tim_kiem.png` | Sơ đồ vẽ trong Google Doc |
| 3.6 "ao so mi trang" | `hinh_trong_bao_cao/Hinh_3.6_ao_so_mi_trang.png` | Top-5 trong `3.3_tim_kiem/bang_3.7_gan_nhan_tay/runs.json`, nhãn trong `labels.json` |
| 4.2 Triển khai dịch vụ AI | `hinh_trong_bao_cao/Hinh_4.2_trien_khai_AI.png` | Sơ đồ trong Doc |
| 4.6–4.9 Giao diện tìm kiếm, gợi ý, thử đồ, chatbot | `hinh_trong_bao_cao/Hinh_4.6…4.9_*.png` | Ảnh chụp màn hình: `results/man_hinh_do_an_2026-12-03/` (danh sách: `DANH_SACH.md`) |

Ảnh khác dùng khi phân tích, không có trong báo cáo: lỗi đổi dáng `3.2_thu_do/bang_3.2_chon_mo_hinh/loi_*.jpg`,
`results/check_forward/*.jpg`, `results/gate_*/*.jpg`, `results/xem_lai_a07/`, demo `results/demo_tryon/`.

## 2. Bảng và số liệu — Chương 3

### 3.2 Thử đồ ảo

| Mục | File (trong thư mục này) | Script tạo ra | Đã kiểm |
|---|---|---|---|
| **Bảng 3.2** chọn mô hình (150 ảnh, chấm mù 3 người) | `3.2_thu_do/bang_3.2_chon_mo_hinh/`: `ratings/*.csv` (3 người chấm), `key.json` (A/B/C/D → mô hình), `wild.jsonl` (loại đồ); thời gian: `BANG_DO_TOC_DO_VRAM.md` | trang chấm `scripts/data/make_blind_v2.py`; sinh ảnh + đo tốc độ trên 4060: `~/vton_bench/e2ew_{deco,catvton,fastfit,mobile}.py` (**ngoài repo**, xem mục 4); bảng tốc độ `scripts/bench/make_bench_xlsx.py` | ✔ 72/86/62/68% (`kiem_tra_so_lieu.py`) |
| **Bảng 3.3** dữ liệu train (5.919 cặp) | `3.2_thu_do/bang_3.3_du_lieu_train/index_train.jsonl` (ft2/ft3), `index_train_ft1.jsonl` (ft1, 5.465 cặp) | crawl `scripts/data/crawl_*.py` → lọc `classify_worn_flat.py`, `filter_pairs.py`, `classify_siglip.py`, `apply_siglip_filter.py` → `scripts/train/prep_deco_data.py` → `scripts/train/select_balanced.py` | ✔ đủ 6 nhóm |
| 3.2.6 kiểm tra code train (loss 0,027 / 0,047) | `3.2_thu_do/muc_3.2.6_kiem_tra_code_train/check_forward_150.log` | `scripts/train/check_forward.py` | ✔ 0,0267 / 0,0466 |
| 3.2.6 cấu hình train ft3 | `…/ft3_args.json` (lr 1e-5, batch 32, 2.000 bước, DREAM 10, bỏ đồ 10%), `ft3_train_log.csv` (loss từng bước) | `scripts/train/train_deco.py` qua `scripts/vast/train_deco.sh`; trộn α 0,7: `scripts/train/merge_wise.py` | ✔ |
| **Bảng 3.4** SSIM/LPIPS DressCode 300 cặp | `results/dc_local/{orig,a07,ft3_final,wise_ft3_a07}/metrics.txt` (tính lại 06/12 từ ảnh local) | sinh ảnh `scripts/vast/dc_eval.sh` (Vast); tính điểm local `scripts/tryon_eval/dc_eval_local.sh` (evaluation.py chính thức của DeCo) | ✔ 4 cột Gốc / ft2 trộn / ft3 / ft3_a07 khớp 4 chữ số; ✘ cột ft2 thô (không có ảnh local) |
| 3.2.8c hai lỗi đặc trưng (0/21, 1/14, ft1 2/21 3/14) | `3.2_thu_do/muc_3.2.8c_hai_loi_dac_trung/`: `gate_ft1/`, `gate_ft3/body_coverage.json` + 2 file nhãn | đo da `scripts/data/body_coverage.py`, đếm `scripts/tryon_eval/gate_metrics.py` | ✔ |
| **Bảng 3.5** chấm mù cuối (142 mẫu, 3 người) | `3.2_thu_do/bang_3.5_cham_mu_cuoi/`: `ratings/*.csv`, `key.json`, `final_pairs.jsonl` (cặp ghép theo luật), `reserved_products.jsonl` (sp giữ riêng) | ghép cặp `scripts/data/make_final_blind.py`, sinh ảnh `scripts/tryon_eval/run_final_blind.py`, trang chấm + tính điểm `scripts/data/make_blind_final.py` | ✔ 63%→68%, p 0,180; áo p 0,062 |

Lệnh tính lại:
```bash
python3 KET_QUA_BAO_CAO/kiem_tra_so_lieu.py                                          # Bảng 3.2, 3.3, 3.7
python3 scripts/data/make_blind_final.py --score "results/final_blind/ratings/*.csv"  # Bảng 3.5 (Wilson + McNemar)
python3 scripts/tryon_eval/gate_metrics.py results/gate_ft3 orig ft3_a07              # 3.2.8c (0/21, 0/14 so với gốc 0/21, 1/14)
python3 scripts/tryon_eval/gate_metrics.py results/gate_ft1 orig final                # ft1: 2/21, 3/14
```

### 3.3 Tìm kiếm

| Mục | File | Script | Đã kiểm |
|---|---|---|---|
| **Bảng 3.6** dòng "SigLIP2 gốc" | `3.3_tim_kiem/bang_3.6_tieng_viet/siglip2-so400m-patch14-384.log` (lần chạy 02/11) | `scripts/siglip_vn_eval.py`; bộ đánh giá `results/siglip_vn/eval_vn.jsonl` (`scripts/data/make_vn_retrieval_eval.py`) | ✔ (xem lưu ý mục 4) |
| **Bảng 3.6** 3 dòng tinh chỉnh | `…/ft/so400m_hm_en.json`, `so400m_vn.json`, `so400m_all.json` (dòng chọn) | train `scripts/train/siglip_text_lora.py`, dữ liệu `scripts/data/make_siglip_train.py`; log train `so400m_*.log` | ✔ |
| H&M val R@10 86,3 → 94,4 | `…/so400m_all.log` (epoch 0 → epoch 2) | như trên | ✔ |
| Dịch sang tiếng Anh rồi tìm (37,9 → 27,1) | `…/dich_sang_anh/siglip2-so400m-patch14-384.json` | `scripts/data/translate_mt.py` + `siglip_vn_eval.py` | ✔ |
| NDCG@10 22,7 → 32,4 [8,3; 10,9] | `…/ndcg.json` | `scripts/siglip_ndcg.py` | ✔ |
| McNemar p < 0,0001 / 0,16–0,41 | thứ hạng từng truy vấn: `…/siglip2-so400m-patch14-384_ranks.json`, `ft/so400m_*_ranks.json` | `scripts/siglip_vn_eval.py` ghi `_ranks.json`; kiểm định `scripts/siglip_mcnemar.py` | ✔ p < 0,0001 (cả 3 loại); 0,41 / 0,17 / 0,16 |
| **Bảng 3.7** 121 truy vấn gán nhãn tay | `3.3_tim_kiem/bang_3.7_gan_nhan_tay/`: `queries.jsonl`, `runs.json` (top-10 hai mô hình), `labels.json` (nhãn 0/1/2) | lấy pool `scripts/siglip_manual_pool.py`; tính điểm `kiem_tra_so_lieu.py` (NDCG lợi ích tuyến tính 0/1/2); McNemar Success@10, Wilcoxon, bootstrap: `scripts/siglip_mcnemar.py` | ✔ 56,2/74,4 … 79,6/86,3; McNemar p 0,45; Wilcoxon p < 0,0001; CI [3,4; 10,2] |
| **Bảng 3.8** tìm bằng ảnh | `3.3_tim_kiem/bang_3.8_tim_bang_anh/result.json` | `scripts/siglip_image_search_eval.py` | ✔ 41,5/61,6/69,7 |

### 3.4 Gợi ý
Không có bảng số. Câu "không có kết quả nào vi phạm ràng buộc" (sai nhóm / giới tính / trùng sp) = `scripts/check_search_api.py` (cần search-service đang chạy), không lưu file kết quả.

### 3.5 Chatbot

| Mục | File | Script | Đã kiểm |
|---|---|---|---|
| **Bảng 3.10** (lần 2, 10/11, 70 kịch bản test) | `3.5_chatbot/bang_3.10_lan_2_10-11/eval_scenarios_test_gpt-4.1-mini.json` + `after_catalog_A.log` (cuối log có bảng tổng + McNemar) | `scripts/chatbot_eval/eval_chatbot.py` | ✔ 97,1/92,9/82,9%; 2,91/1,71/1,83 s; p 0,0063 và 0,25 |
| Lần 1 (07/11): 97,1% vs B2 87,1%, p 0,016 | `3.5_chatbot/lan_1_07-11/` | như trên | ✔ p 0,0156 |
| Kiểm tra độ bền 10 kịch bản tấn công | `3.5_chatbot/kiem_tra_do_ben/` (mã hợp lệ: mô hình sinh 62%, hiển thị 100%) | như trên | ✔ |
| Bộ kịch bản (100 + 10) | `3.5_chatbot/bo_kich_ban/scenarios.jsonl`, `robustness.jsonl` | `scripts/chatbot_eval/make_scenarios.py` | ✔ |

## 3. Chương 4

| Mục | Nguồn |
|---|---|
| Bảng 3.1 / 4.3: VRAM thử đồ 4,2 GB, tìm kiếm 2,4 GB (1,6 GB nếu ảnh chạy CPU), tổng 6,7 GB | `results/vram/2026-12-06/vram.json` (+ log server), script `scripts/bench/measure_vram.py` (nvidia-smi theo tiến trình, gồm CUDA context): thử đồ đỉnh 4.206 MiB, tìm kiếm 2.422 MiB (CPU ảnh: 1.560 MiB), chạy chung tổng card 6.685 MiB. Quyển ghi «GB» = nghìn MiB (4,2 / 2,4 / 1,6 / 6,7); đổi chuẩn GiB thì 4,1 / 2,4 / 1,5 / 6,5 |
| Thời gian thử đồ 2,4 s (Bảng 3.2) | `3.2_thu_do/bang_3.2_chon_mo_hinh/BANG_DO_TOC_DO_VRAM.md` |
| Ảnh chụp giao diện 4.3–4.24 | `results/man_hinh_do_an_2026-12-03/DANH_SACH.md` |
| Kiểm tra web đầu-cuối | `results/web_e2e_2026-12-03_sau_sua_anh/` (`scripts/e2e_web_ai.py`) |

## 4. Chỗ còn thiếu nguồn (biết trước khi bảo vệ)

1. **Bảng 3.4 cột ft2 thô** không có ảnh local (sinh trên Vast đã huỷ) nên không tính lại được; 4 cột còn lại đã tính lại khớp
   (06/12, `scripts/tryon_eval/dc_eval_local.sh`). Muốn có cột này phải sinh lại ảnh bằng ckpt ft2.
2. **Thí nghiệm "đổi cách ghép đầu vào → loss tăng" (3.2.6) không có log.** Script `scripts/train/check_forward_variants.py` còn,
   chạy lại được trên máy 8 GB.
3. ~~McNemar 3.3.5a chưa có script~~ — XONG 06/12: `scripts/siglip_mcnemar.py` (kèm McNemar/Wilcoxon/bootstrap của 3.3.5b).
4. ~~VRAM chỉ ghi tay~~ — XONG 06/12: `results/vram/2026-12-06/vram.json` (`scripts/bench/measure_vram.py`).
5. **Bảng 3.6 dòng gốc:** số trong PDF lấy từ lần chạy 02/11 (`.log`). File `.json` cùng tên là lần chạy lại 04/11 (để có
   `_ranks.json`), lệch ≤ 0,2 điểm (R@10 q_short 38,0 thay vì 37,9) do sai số tính toán trên GPU.
6. Hình 3.1, 3.5, 4.2 là sơ đồ vẽ trong Google Doc, không có file nguồn.
7. **Code ngoài repo — ĐÃ CHÉP 06/12** vào `scripts/bench/vton_bench/`: `e2e_*.py`, `e2ew_*.py`, `summarize_e2e.py`, `bench_dc60.jsonl`,
   `wild150.jsonl` (`gate_metrics.py` giờ đọc bản trong repo; chạy lại vẫn 0/21, 1/14 → 0/21, 0/14). Các script này vẫn chạy trong
   `~/vton_bench` vì import `deco_src/` (mã chính thức DeCo-VTON, commit `d57a40e`, không chép vì là mã của tác giả — trích nguồn GitHub).
