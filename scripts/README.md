# Hướng dẫn code phần AI — mỗi file làm gì

_Cập nhật: 07/10/2026. Trạng thái và quyết định mới nhất xem `PROJECT_STATUS.md`. Giải thích chi tiết bên trong từng file quan trọng: `GIAI_THICH_CHI_TIET.md`._

## Quy ước chung

- **Hai nơi chạy code.** `scripts/data/` và `scripts/compute_fid.py` chạy ở **máy của bạn** (không cần GPU).
  `scripts/vast/` chạy trên **máy GPU thuê ở Vast.ai**: được chép lên `/workspace/scripts/`, dữ liệu nằm trong `/workspace/`.
  Các file `push_*.sh` là ngoại lệ — chạy ở máy bạn để đẩy dữ liệu lên máy Vast.
- **Ba môi trường Python trên máy Vast**, mỗi mô hình một môi trường vì cần phiên bản thư viện khác nhau:
  `venv` (IDM-VTON: Python 3.10, torch 2.0.1), `venv_catvton` (torch 2.4.0), `venv_fastfit` (torch 2.4.0).
- **Nguyên tắc chung:** không sửa code gốc của các repo mô hình. Muốn đổi gì thì viết file bọc ngoài, để kết quả
  còn so được với số liệu của tác giả. Các bước tốn nhiều giờ GPU luôn có chế độ chạy thử ngắn trước.

```
 A. Baseline VITON-HD ──► B. Decision gate ──► C. Fine-tune LoRA (đã viết, tạm hoãn)
       (28/09)                 (03/10)

 E. Gom dữ liệu ──► F. So sánh 3 mô hình ──► G. Chấm mù ──► chọn mô hình ──► (sắp tới) dựng dữ liệu train
   (05–06/10)          (05–06/10)              (chờ chấm)

 D. SigLIP2 tìm kiếm (đóng góp thứ hai, chạy độc lập)
```

---

## A. Baseline: chạy IDM-VTON và CatVTON gốc trên VITON-HD _(đã chạy 28/09 → `docs/BAO_CAO_BASELINE_VTON.md`)_

Mục đích: đo xem mô hình có sẵn (chưa tinh chỉnh) làm tốt tới đâu với áo, để có mốc so sánh và căn cứ chọn IDM-VTON.

| File | Chức năng |
|---|---|
| `vast/setup_env.sh` | Cài môi trường IDM-VTON đúng phiên bản tác giả dùng, tải trọng số `yisol/IDM-VTON` (~28 GB). Chặn GPU RTX 50xx (torch 2.0.1 không chạy được) |
| `vast/get_vitonhd.sh` | Tải VITON-HD thẳng trên máy Vast từ HuggingFace (5,3 GB, 1–2 phút), kiểm tra mã SHA-256 cho chắc tải đúng file |
| `vast/check_dataset.py` | Kiểm tra mỗi cặp trong file `*_pairs.txt` có đủ ảnh người, ảnh áo, mask, DensePose, đúng kích thước 768×1024 hay không. Thiếu thì báo lỗi |
| `vast/run_eval.sh` | Chạy IDM-VTON trên N cặp test (`N=all` = đủ 2.032 cặp), đo VRAM và giây/ảnh, rồi gọi `compute_metrics.py`. Có thêm tuỳ chọn `LORA=` để chấm mô hình đã gắn LoRA với cùng cấu hình |
| `vast/compute_metrics.py` | Tính **SSIM** (độ giống về cấu trúc) và **LPIPS** (khác biệt theo cảm nhận) giữa ảnh sinh ra và ảnh gốc, ghép theo tên file. Dùng chung cho mọi mô hình để đo cùng một cách |
| `compute_fid.py` | Tính **FID/KID** (khoảng cách giữa phân phối ảnh sinh ra và ảnh thật, qua mạng InceptionV3), bằng thư viện clean-fid |
| `vast/setup_catvton.sh` | Cài CatVTON vào môi trường riêng, tải trọng số |
| `vast/run_catvton.sh` | Chạy CatVTON trên VITON-HD với thông số mặc định của tác giả, đo bằng cùng `compute_metrics.py` |
| `vast/catvton_infer.py` | Bọc ngoài `inference.py` của CatVTON để **chọn được checkpoint** (`vitonhd` 512 hoặc `mix` 1024), vì code gốc luôn lấy checkpoint trùng tên tập dữ liệu |

## B. Decision gate: đo chi phí tinh chỉnh _(đã chạy 03/10 → `results/decision_gate/`)_

Mục đích: trước khi tốn tiền huấn luyện thật, đo xem tinh chỉnh có vừa VRAM không và tốn bao nhiêu giờ/tiền mỗi epoch.

| File | Chức năng |
|---|---|
| `vast/push_train_subset.sh` | *(máy bạn)* Đẩy 200 cặp train VITON-HD (~60 MB) lên máy Vast, đủ để đo mà không phải đẩy cả 4,7 GB |
| `vast/ft_probe.py` | Huấn luyện thử 20 bước cho 3 cách: chỉ up-block, LoRA hạng 8, toàn bộ UNet. Đo VRAM đỉnh, giây/bước, số tham số được huấn luyện, rồi quy ra giờ và USD cho mỗi epoch. Xuất phát từ trọng số đã công bố (khác `train_xl.py` gốc, vốn huấn luyện lại từ SDXL) |
| `vast/measure_inference.py` | Đo lặp lại VRAM và thời gian suy luận bằng `torch.cuda` (3 lần × 8 ảnh, batch 1 và 2). Đây là nguồn của con số 4,5 giây/ảnh, 16,4 GB |
| `vast/run_decision_gate.sh` | Chạy lần lượt hai việc trên với mọi cấu hình. Cấu hình nào hết VRAM thì ghi `oom` rồi chạy tiếp cấu hình sau |

Kết quả: LoRA r8 batch 4 dùng 33 GB, khoảng 1,3 giờ và 2,8 USD mỗi epoch → khả thi.

## C. Tinh chỉnh LoRA _(đã viết và kiểm tra trên CPU; CHƯA chạy GPU — tạm hoãn vì lệch miền dữ liệu)_

Mục đích: tinh chỉnh IDM-VTON bằng LoRA. Sẽ dùng lại khi đã có dữ liệu quần/váy, nếu IDM-VTON được chọn.

| File | Chức năng |
|---|---|
| `vast/lora_utils.py` | Gắn, lưu, nạp và gộp LoRA vào TryonNet. LoRA học thêm 2 ma trận nhỏ A, B cho mỗi lớp attention: W' = W + B·A. B khởi tạo bằng 0 nên lúc đầu mô hình giống hệt bản gốc. File LoRA chỉ khoảng 45 MB |
| `vast/train_lora.py` | Vòng huấn luyện: loss MSE giữa nhiễu dự đoán và nhiễu thật, chỉ cập nhật tham số LoRA. Lưu LoRA sau mỗi epoch, lưu trạng thái mỗi 500 bước để **tự chạy tiếp** nếu máy bị ngắt, dừng ngay nếu loss ra NaN |
| `vast/idm_infer_lora.py` | Chạy `inference.py` gốc của IDM nhưng gộp LoRA vào trước, để kết quả so được trực tiếp với baseline |
| `vast/make_val_split.py` | Tách 200 cặp train làm tập validation (VITON-HD không có sẵn) bằng symlink, không chép ảnh. Tập test chỉ dùng đúng một lần ở cuối |
| `vast/run_train_lora.sh` | Quy trình đầy đủ: chạy thử khoảng 8 phút → chấm val của mô hình gốc → huấn luyện từng epoch và chấm val → chọn epoch có LPIPS val tốt nhất → chấm test đúng một lần |

## D. SigLIP2 tìm kiếm thời trang _(đóng góp thứ hai; baseline zero-shot đã chạy 28/09 → `results/siglip_zeroshot/`)_

| File | Chức năng |
|---|---|
| `vast/hm_make_pilot.py` | Tạo tập thí điểm H&M: T-shirt + Trousers, 8.004 ảnh. Chia train/val/test **theo mã sản phẩm** để cùng một sản phẩm không lọt sang cả train lẫn test. Câu mô tả dạng "<màu> <tên>. <mô tả>" |
| `vast/siglip_zeroshot.py` | Đo **Recall@1/5/10** của SigLIP2 chưa tinh chỉnh, theo cả hai chiều chữ → ảnh và ảnh → chữ |
| `vast/run_siglip_zeroshot.sh` | Chạy hai bước trên cho 3 kích cỡ mô hình (base, large, so400m) |
| `data/make_vn_retrieval_eval.py` | Bộ đánh giá **tiếng Việt** (2.476 sp shop VN, 1 ảnh + truy vấn ngắn/dài) → `results/siglip_vn/eval_vn.jsonl`. Không dùng để train |
| `siglip_vn_eval.py` | Đo R@1/5/10 chữ Việt → ảnh trên bộ trên (local 4060), kèm VRAM và ms/truy vấn. `--model` nhận cả thư mục model đã train; ghi thêm `*_ranks.json` (thứ hạng từng truy vấn, để chạy McNemar) |
| `siglip_catalog_check.py` | Kiểm tra trên catalog thật của web (`pairs_final_all.jsonl`): precision@10 đúng loại/giới tính + ảnh top-5 của 10 truy vấn màu/kiểu dáng để xem bằng mắt |
| `data/translate_mt.py` | Dịch máy local Anh ↔ Việt (VinAI Translate v2): dịch truy vấn đánh giá sang Anh (mốc so sánh), dịch mô tả H&M sang Việt |
| `data/make_siglip_train.py` | Dữ liệu train song ngữ: H&M (bản HF có ảnh, ghép `articles.csv` → câu ngắn tiếng Việt theo mẫu "áo thun nữ màu đen") + 16 shop VN mới crawl (`VN_shops/haravan_train/`, không trùng shop/tên với bộ đánh giá) |
| `train/siglip_text_lora.py` | Train local 8 GB: khoá phần ảnh (cache vector ảnh), LoRA phần chữ, sigmoid loss; chọn epoch theo shop val `degrey.vn`; lưu `runs/siglip/<tên>/merged` |

## E. Gom dữ liệu áo/quần/váy _(chạy 05–06/10 ở máy bạn; không cần form duyệt)_

Mục đích: VITON-HD chỉ có áo và người mẫu châu Âu chụp studio. Cần thêm dữ liệu có quần/váy, người châu Á, ảnh đời thường.

| File | Chức năng | Kết quả |
|---|---|---|
| `data/remote_zip.py` | Đọc file zip nằm trên mạng mà **không tải cả file**: chỉ tải đúng đoạn byte cần, bằng HTTP Range. Ghép được zip bị chia thành nhiều phần. Link CDN hết hạn thì tự lấy link mới | (thư viện dùng chung) |
| `data/get_zip_subset.py` | Dùng `remote_zip` để tải **một vài thư mục** trong zip, chia khúc ~64 MB tải song song, chạy lại thì bỏ qua file đã có | `DressCode/` (12 GB thay vì 74 GB), `ViViD/` |
| `data/get_glance.py` | Tải bộ Glance (ảnh AI sinh, CC BY 4.0) và bung file parquet ra đúng cấu trúc thư mục VITON-HD | `Glance/` (45.365 cặp train) |
| `data/get_deepfashion2.py` | Đọc chú thích DeepFashion2 rồi **tự ghép cặp**: ảnh món đồ không người mặc + ảnh người mặc chính diện đúng món đó. Không lấy ảnh nghiêng hay quay lưng. Chỉ tải ảnh nằm trong cặp | `DeepFashion2/` (39.600 cặp, người châu Á, ảnh đời thường) |
| `data/get_canifa.py` | Tải ảnh Canifa từ danh sách có sẵn trên HuggingFace, chia áo/quần/váy theo tên sản phẩm | `VN_shops/canifa/` |
| `data/crawl_canifa.py` | Crawl canifa.com qua sitemap (chậm, ít luồng), lấy ảnh gốc, **gom ảnh theo màu** để sau này ghép đúng ảnh đồ với ảnh người mặc cùng màu | `VN_shops/canifa_site/` (4.703 ảnh) |
| `data/get_eval_sets.py` | Tải 2 bộ **chỉ để đánh giá**: Tstars-VTON (Taobao, ảnh đời thường; chỉ giữ mẫu thử một món) và VTONQA | `eval_sets/` |

## F. So sánh 3 mô hình IDM-VTON / CatVTON / FastFit _(chạy 05–06/10 → `results/compare/`, `docs/BAO_CAO_SO_SANH_3_MODEL.md`)_

Mục đích: IDM-VTON chưa từng học quần và váy. Cần biết mô hình nào hợp nhất trước khi chuẩn bị dữ liệu và huấn luyện.

| File | Chạy ở | Chức năng |
|---|---|---|
| `data/make_compare_sets.py` | máy bạn | Dựng `compare_data/`. (A) 300 cặp DressCode (100/loại) cho cả 3 mô hình **cùng một danh sách**, nhưng mỗi mô hình ở đúng định dạng riêng của nó. (B) 150 ảnh đời thường; bỏ ảnh trẻ em, ảnh quá dọc, ảnh quá nhỏ |
| `vast/push_compare.sh` | máy bạn | Đẩy `compare_data/` và script lên máy Vast |
| `vast/setup_all.sh` | Vast | Cài môi trường IDM-VTON và CatVTON **song song**, rồi gọi `setup_compare.sh` |
| `vast/setup_compare.sh` | Vast | Tải trọng số tiền xử lý thật của IDM-VTON (trong git chỉ có file trỏ), cài thư viện tạo mask cho CatVTON, tạo môi trường FastFit và tải trọng số. Cuối cùng **thử import cả 3 mô hình** để bắt lỗi trước khi tốn giờ GPU |
| `vast/run_compare.sh` | Vast | Chạy 3 mô hình song song. (A) DressCode bằng script chính thức của tác giả, (B) ảnh đời thường. Sau đó tính SSIM/LPIPS. `SMOKE=1` để chạy thử. Một mô hình lỗi thì hai mô hình kia vẫn chạy tiếp |
| `vast/wild_idm.py`, `wild_catvton.py`, `wild_fastfit.py` | Vast | Chạy từng mô hình trên ảnh đời thường **đúng như demo của tác giả**: tự tạo mask từ ảnh gốc theo loại đồ rồi sinh ảnh. Lưu ảnh kết quả, ảnh mask và log (giây/ảnh, lỗi) |
| `vast/dc_fastfit.py` | Vast | Chạy FastFit trên DressCode bằng dữ liệu chính thức. Cần file này vì script chính thức của FastFit lỗi khi nhận tensor |
| `vast/fid_compare.sh` | Vast | Tính FID/KID theo từng mô hình và từng loại đồ |

## G. Chấm mù _(chờ bạn chấm)_

| File | Chức năng |
|---|---|
| `data/make_blind_sheet.py` | **Tạo trang chấm**: với mỗi mẫu, xếp ngẫu nhiên 3 kết quả thành A/B/C (ẩn tên mô hình), lưu khoá giải mã riêng ra `key.json`. **Tổng hợp điểm** (`--score ratings.csv`): giải mã A/B/C, in bảng điểm theo mô hình và theo loại đồ |
| `data/blind_sheet_template.html` | Giao diện chấm: 3 tiêu chí (đồ đúng 1–5, người giữ nguyên 1–5, có lỗi rõ), nút xem mask để biết lỗi do tạo mask hay do sinh ảnh. Tự lưu trong trình duyệt, xuất CSV |

---

## Tiếp theo: code còn thiếu (viết sau khi chọn mô hình)

1. Trích khung hình từ video ViViD thành ảnh người mặc.
2. Tách ảnh Canifa thành cặp ảnh trải phẳng + ảnh người mặc (dùng bộ nhận dạng dáng người để phân loại).
3. Lọc ảnh món đồ bị thiếu của DeepFashion2 (quá nhỏ, tỉ lệ khung lạ).
4. Gộp mọi nguồn về **một định dạng** của mô hình được chọn, chia train/val/test theo sản phẩm và theo người.
5. Tạo mask và DensePose bằng **một pipeline chung** cho mọi nguồn (cần GPU).
6. Sửa `train_lora.py` / `run_train_lora.sh` để đọc dữ liệu gộp có quần/váy, rồi huấn luyện thử khoảng 500 bước và
   chấm trên cả ảnh đời thường trước khi huấn luyện đủ.
