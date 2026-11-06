# Giải thích chi tiết các file code quan trọng

_Bổ sung cho `scripts/README.md` (README chỉ tóm tắt mỗi file làm gì). File này giải thích **bên trong chạy thế nào**,
**vì sao chọn như vậy**, và **câu hội đồng có thể hỏi**. Cập nhật 07/10/2026._

---

## 1. LoRA cho IDM-VTON

### 1.1. `vast/lora_utils.py` — gắn / lưu / nạp LoRA

**Ý tưởng LoRA.** Mỗi lớp attention có ma trận trọng số W (kích thước d×d, rất lớn). Thay vì sửa W, ta giữ W cố định
và học thêm hai ma trận nhỏ: A (r×d) và B (d×r), với r = 8. Khi chạy: **W' = W + (α/r)·B·A**. Ở đây α = r, nên hệ số
α/r = 1. B được khởi tạo bằng 0, nên lúc bắt đầu B·A = 0 và mô hình **giống hệt bản gốc**; huấn luyện chỉ học phần chênh lệch.

| Hàm | Làm gì |
|---|---|
| `add_lora(unet, rank)` | Gắn LoRA vào các lớp `to_q`, `to_k`, `to_v`, `to_out.0` (các phép chiếu Q/K/V/output của attention) trong down/mid/up blocks của TryonNet, dùng thư viện `peft`. Chỉ các tham số LoRA được bật `requires_grad` |
| `lora_state_dict` / `save_lora` | Chỉ lấy các tensor có tên chứa `lora_`, lưu thành file `.safetensors` (~45 MB), ghi rank vào metadata |
| `load_lora(unet, path, merge)` | Đọc rank từ file → gắn LoRA → nạp trọng số. **Kiểm tra tên tensor trong file khớp đúng với mô hình**, sai một tên là báo lỗi ngay (tránh trường hợp LoRA không được nạp mà vẫn chạy tiếp). `merge=True`: cộng hẳn B·A vào W, để lúc suy luận không chậm hơn mô hình gốc |

**Vì sao như vậy:**
- Biểu thức chọn lớp **cố ý loại trừ Resampler của IP-Adapter** (`encoder_hid_proj`). Resampler cũng có lớp tên `to_q`,
  nhưng nó mã hoá ảnh đồ, không phải phần sinh ảnh.
- Kết quả: 11,6 triệu tham số được huấn luyện (0,39% của UNet), trên 560 lớp.

**Hội đồng có thể hỏi:**
- *Vì sao LoRA mà không tinh chỉnh toàn bộ?* Ít tham số → gradient và trạng thái optimizer nhỏ → tốn ít VRAM. Đã đo:
  33 GB so với 42 GB khi tinh chỉnh toàn bộ. W gốc giữ nguyên nên ít "quên" kiến thức cũ. LoRA là một file riêng, bật
  tắt được, web luôn quay về được mô hình gốc.
- *Vì sao r = 8?* Mức phổ biến cho tinh chỉnh nhẹ. Có thể làm thí nghiệm phụ so r = 4 với r = 16.

### 1.2. `vast/train_lora.py` — vòng huấn luyện

**Một bước huấn luyện (`train_step`)** — giống hệt `train_xl.py` của tác giả:
1. Dùng VAE nén ảnh thành **latent** (nhỏ hơn 8 lần mỗi chiều): ảnh người, ảnh người đã che vùng đồ, ảnh DensePose.
2. Thu nhỏ mask vùng cần vẽ xuống kích thước latent.
3. Chọn **ngẫu nhiên một mức nhiễu t**, cộng nhiễu vào latent ảnh người → `noisy`.
4. Ghép thành đầu vào **13 kênh**: noisy (4) + mask (1) + ảnh đã che (4) + pose (4). Đây là lý do conv_in của IDM-VTON có 13 kênh.
5. Các tín hiệu điều kiện: câu mô tả qua 2 bộ mã hoá chữ CLIP (kiểu SDXL); ảnh đồ qua CLIP vision → Resampler
   (IP-Adapter); ảnh đồ qua **GarmentNet** (`unet_encoder`) để lấy đặc trưng chi tiết.
6. TryonNet đoán lại nhiễu đã cộng vào → **loss = MSE(nhiễu đoán, nhiễu thật)**.
7. Lan truyền ngược, **chỉ LoRA được cập nhật**: AdamW, lr 1e-4, weight decay 0,01, cắt độ lớn gradient ở 1,0.

**Các chi tiết kỹ thuật (đều là bài học từ decision gate):**
- Các mô-đun đóng băng chạy fp16. UNet ở fp32 nhưng tính trong `autocast bf16`, để tiết kiệm VRAM mà vẫn ổn định số học.
- Gradient checkpointing: không giữ kết quả trung gian, khi lan truyền ngược thì tính lại → đổi thêm thời gian lấy ít VRAM hơn.
- Phải bật `requires_grad` cho tensor đầu vào, vì kiểu checkpoint "reentrant" cần vậy thì LoRA mới nhận được gradient.
  Lỗi này đã gặp thật ở decision gate.
- Tắt mem-efficient attention, vì torch 2.0.1 trên H100 lỗi khi lan truyền ngược qua nó; dùng flash attention thay thế.

**Chống mất tiền khi máy Vast bị ngắt:**
- Mỗi 500 bước lưu `state.pt` gồm LoRA, optimizer, epoch và bước. Ghi ra file tạm rồi mới đổi tên, nên máy tắt giữa chừng
  không làm hỏng bản lưu cũ.
- Thứ tự xáo dữ liệu cố định theo (seed, epoch). Chạy lại thì bỏ qua đúng các mẫu đã huấn luyện.
- Loss ra NaN/vô cùng thì lưu trạng thái và **dừng ngay**.
- Lưu LoRA sau mỗi epoch (`lora_epochN.safetensors`) và ghi loss từng bước vào `train_log.csv`.

**Hội đồng có thể hỏi:**
- *Vì sao lr 1e-4 trong khi tác giả dùng 1e-5?* 1e-5 của tác giả là cho tinh chỉnh toàn bộ mô hình. LoRA thường cần lr
  cao hơn vì chỉ học một phần nhỏ.
- *Loss giảm có nghĩa là ảnh đẹp hơn không?* Không chắc, vì t được chọn ngẫu nhiên nên loss dao động mạnh. Vì vậy chọn
  epoch dựa trên LPIPS của tập validation (`run_train_lora.sh`), không dựa trên loss.

### 1.3. `vast/run_train_lora.sh` + `make_val_split.py` + `idm_infer_lora.py`
- `make_val_split.py`: tách 200 cặp train làm validation bằng symlink. **Tập test chỉ chấm một lần ở cuối**; chọn epoch
  bằng val. Dùng test để chọn epoch là "nhìn đáp án trước".
- `run_train_lora.sh`: chạy thử (20 bước, rồi chạy tiếp tới 30 bước để kiểm tra khả năng tự chạy tiếp, sinh thử 4 ảnh)
  → chấm val của mô hình gốc (epoch 0) → mỗi epoch: huấn luyện + chấm val → chọn epoch có LPIPS val thấp nhất →
  chấm test 2.032 cặp với cùng cấu hình baseline.
- `idm_infer_lora.py`: "chen" vào hàm nạp UNet của `inference.py` gốc để gộp LoRA ngay sau khi nạp. Mọi thứ khác giữ
  nguyên, nên so được trực tiếp với baseline.

---

## 2. Các chỉ số đánh giá

### 2.1. `vast/compute_metrics.py` — SSIM và LPIPS (so từng cặp ảnh)
- **Ghép cặp theo tên file**: ảnh sinh ra và ảnh gốc cùng tên. Có thể đưa cả hai về cùng kích thước (`--size W H`)
  khi so các mô hình khác độ phân giải.
- **SSIM** (thư viện torchmetrics, ảnh [0,1]): so độ sáng, độ tương phản và cấu trúc theo từng vùng nhỏ. Càng gần 1 càng giống.
- **LPIPS** (mạng AlexNet, ảnh [-1,1]): đưa hai ảnh qua mạng nơ-ron, so các đặc trưng ở nhiều tầng. Gần với cảm nhận của
  người hơn SSIM. Càng thấp càng tốt.
- Ghi điểm từng ảnh ra `*_per_image.csv`. Từ file này tính được tỉ lệ ảnh mô hình A tốt hơn mô hình B, như các con số
  77–98% trong báo cáo so sánh.
- Đo kèm: VRAM đỉnh (đọc log `nvidia-smi`) và giây/ảnh (khoảng thời gian giữa các lần lưu ảnh).

### 2.2. `compute_fid.py` — FID và KID (so hai phân phối)
- Đưa mọi ảnh qua mạng **InceptionV3**, lấy vector 2.048 chiều. **FID** xem hai tập vector như hai phân phối Gauss rồi
  đo khoảng cách giữa chúng (so trung bình và hiệp phương sai). **KID** dùng độ đo MMD với kernel đa thức.
- Dùng `clean-fid` (giống `eval.py` của CatVTON), nên cách đổi kích thước ảnh nhất quán.
- *Vì sao KID ra số âm ở thí nghiệm so sánh?* KID là ước lượng **không chệch**: giá trị thật gần 0 mà mẫu ít (100 ảnh)
  thì nhiễu ước lượng có thể làm kết quả âm. Đây không phải lỗi code, nhưng không dùng được để kết luận. FID với ít ảnh
  thì bị chệch (bị đẩy cao lên), nên chỉ dùng để so tương đối giữa các mô hình chạy cùng số ảnh.

---

## 3. So sánh 3 mô hình — vì sao công bằng

### 3.1. `data/make_compare_sets.py`
- **Phần A (DressCode):** chọn 100 cặp mỗi loại **rải đều trên cả tập test** (lấy cách quãng, không lấy 100 cặp đầu), để
  không bị lệch về một nhóm sản phẩm. Ghép đúng món người đang mặc (paired) → có ảnh đáp án.
  Cùng một danh sách cặp, nhưng dựng ra **ba định dạng**, mỗi mô hình đúng định dạng của tác giả:
  - IDM: ảnh, khung xương, bản đồ phân vùng, keypoint, DensePose của tác giả IDM, câu mô tả;
  - CatVTON: ảnh + mask từ DressCode-Test;
  - FastFit: người, đồ, mask, DWPose.
- **Phần B (ảnh đời thường):** Tstars 35/loại + VTONQA 15/loại. Bỏ ảnh trẻ em (web bán đồ người lớn). Bỏ ảnh quá dọc vì
  cả 3 demo đều cắt về khung 3:4, ảnh dọc sẽ mất tới 44% chiều cao (mất đầu hoặc chân). Bỏ ảnh cạnh ngắn dưới 512 px.
- Toàn bộ là symlink, không chép ảnh; khi đẩy lên máy GPU dùng `rsync -L` để chép nội dung thật.

### 3.2. `vast/run_compare.sh`
- **Mỗi mô hình dùng script, tiền xử lý và thông số mặc định của chính tác giả**: IDM 30 bước, guidance 2,0; CatVTON và
  FastFit 50 bước, guidance 2,5. Cả 3 sinh ảnh 1024×768. Mình không tự chỉnh để có lợi cho mô hình nào.
- **Đo bằng cùng một code** (`compute_metrics.py`) cho cả 3.
- Ba mô hình chạy song song trên 1 GPU, mỗi mô hình ghi log riêng; một mô hình lỗi không làm dừng hai mô hình kia.
  Hệ quả: tốc độ đo được không phải tốc độ thật khi chạy một mình.
- `SMOKE=1`: chỉ 2 cặp mỗi loại + 3 ảnh đời thường. Bắt được lỗi trong ~10 phút thay vì sau vài giờ.

### 3.3. `vast/wild_idm.py`, `wild_catvton.py`, `wild_fastfit.py`
Cả ba làm theo pipeline **demo** của từng tác giả, vì đó là cách web thật sẽ chạy: chỉ có ảnh người và ảnh đồ, mọi thứ
khác phải tự tạo.

| | IDM-VTON | CatVTON | FastFit |
|---|---|---|---|
| Cắt ảnh người | giữa, 3:4 → 768×1024 | resize rồi cắt 3:4 | giữa, 3:4 |
| Tạo mask | OpenPose + human parsing → `get_mask_location(loại đồ)` | AutoMasker (DensePose + SCHP) theo loại đồ, làm mờ viền | DWPose + DensePose + SCHP → mask theo **đúng một món** |
| Thông tin thêm | DensePose (detectron2), câu mô tả đồ | — | ảnh pose |

- Mỗi mẫu lưu ảnh kết quả, **ảnh mask**, và một dòng log gồm số giây và lỗi nếu có. Mask được lưu để khi chấm phân biệt
  được lỗi do bước tạo mask (tiền xử lý) với lỗi do bước sinh ảnh.
- Gặp lỗi ở một ảnh (ví dụ không tìm thấy người) thì ghi log rồi chạy ảnh tiếp theo, không dừng cả lượt.
- Ảnh đã sinh thì bỏ qua khi chạy lại.

### 3.4. `vast/dc_fastfit.py`
Script đánh giá chính thức của FastFit (`infer_datasets.py`) đưa **tensor** vào pipeline, nhưng pipeline lại gọi
`person_img.size[1]`. Với tensor, `.size` là một hàm chứ không phải bộ (w, h) → TypeError, và không sinh được ảnh nào.
File này dùng **đúng dữ liệu đó** (person/cloth/mask/dwpose, nhãn upper/lower/overall) nhưng đưa vào **ảnh PIL**, giống
cách demo của tác giả làm.

---

## 4. Các phần tự nghĩ ra để lấy dữ liệu

### 4.1. `data/remote_zip.py` + `get_zip_subset.py` — lấy một phần file zip 74 GB
- **Nguyên lý:** file zip có **mục lục ở cuối file** (central directory) ghi tên, vị trí và kích thước từng file bên trong.
  Máy chủ HuggingFace hỗ trợ **HTTP Range** (tải đoạn byte từ vị trí a tới b).
- `RemoteParts` đóng vai một "file ảo" cho thư viện `zipfile` của Python: mỗi lần `zipfile` cần đọc vị trí nào, nó tải
  đúng đoạn đó (đọc trước 8 MB làm bộ đệm). Bản sao DressCode bị cắt thành 2 phần (`aa`, `ab`): code ghép hai phần thành
  một dải byte liên tục rồi tự tính vị trí nằm ở phần nào. Link CDN có hạn dùng, nên khi lỗi thì lấy link mới và tải lại.
- `get_zip_subset.py`: đọc mục lục → chọn file thuộc thư mục cần → gom các file nằm liền nhau thành khúc ~64 MB → tải
  song song. Với mỗi file trong khúc: đọc header cục bộ (30 byte + tên + phần mở rộng) để biết dữ liệu bắt đầu từ đâu. Ảnh
  lưu không nén → ghi thẳng ra file; file JSON nén deflate → giải nén bằng `zlib`. Ghi ra `.part` rồi mới đổi tên.
  Chạy lại thì bỏ qua file đã đủ kích thước.
- **Kết quả:** lấy 12 GB cần dùng trong file 74 GB, không cần form duyệt bằng email trường.

### 4.2. `data/get_deepfashion2.py` — tự ghép cặp từ DeepFashion2
DeepFashion2 vốn là bộ dữ liệu **tìm kiếm** quần áo, không phải bộ thử đồ. Mỗi ảnh có chú thích cho từng món:
`pair_id` (cùng một sản phẩm), `style` (cùng một kiểu/màu trong sản phẩm đó), `viewpoint` (1 = không người mặc,
2 = chính diện, 3 = nghiêng/sau), `occlusion` (mức bị che), `zoom_in`, `scale`.
- **Khoá ghép cặp** = (pair_id, style, loại đồ) → hai ảnh có cùng khoá là **cùng một món đồ**.
- **Ảnh món đồ:** món có viewpoint = 1. Ưu tiên ảnh của shop, rồi ảnh có ít món nhất. Phát hiện quan trọng: phần lớn ảnh
  loại này do **người mua tự chụp** (treo hoặc trải ra), tức đúng kiểu ảnh điện thoại thật.
- **Ảnh người:** chính diện, che ít hoặc vừa, không zoom, món đồ đủ lớn. **Không lấy ảnh nghiêng/quay lưng**, vì cặp như
  vậy dạy mô hình vẽ họa tiết mặt trước lên lưng — đúng lỗi đã thấy ở IDM-VTON.
- 13 loại đồ của DeepFashion2 được gom thành 3 nhóm: loại 1–6 là áo, 7–9 là quần/short/chân váy, 10–13 là đầm.
- Ghi cả **bounding box** của món đồ, để sau này cắt riêng món đồ ra khỏi ảnh. Chỉ tải những ảnh nằm trong cặp.
- **Kết quả:** 39.600 cặp. Hạn chế: ảnh nhỏ (cao trung vị 624 px), một số ảnh món đồ chụp thiếu.

---

## 5. Các file còn lại (ngắn)

| File | Điểm cần biết |
|---|---|
| `data/get_glance.py` | Đọc parquet theo từng nhóm hàng cho đỡ tốn RAM. Tên file ảnh và mask giữ đúng kiểu VITON-HD (`*_mask.png`) nên IDM đọc được ngay |
| `data/crawl_canifa.py` | Lấy danh sách sản phẩm từ sitemap. Chỉ giữ ảnh có tên bắt đầu bằng mã sản phẩm (bỏ ảnh của sản phẩm gợi ý), bỏ ảnh thu nhỏ, gom theo mã màu. 4 luồng, nghỉ 0,5 giây giữa các trang để không làm phiền web |
| `data/get_canifa.py` | Suy ra loại đồ từ tên sản phẩm. "chân váy" phải xét **trước** "váy", nếu không chân váy sẽ bị xếp nhầm vào đầm |
| `data/get_eval_sets.py` | Tstars chỉ giữ mẫu đúng một món thuộc áo/quần/chân váy/đầm. VTONQA lấy danh sách file từ "siblings" vì API "tree" chỉ trả khoảng 1.000 file đầu (lỗi đã gặp) |
| `data/make_blind_sheet.py` | Xáo cả thứ tự A/B/C trong mỗi mẫu lẫn thứ tự các mẫu. Khoá giải mã để ở `key.json` riêng, không nằm trong trang, để người chấm không xem trộm được |
| `vast/setup_compare.sh` | File trong `IDM-VTON/ckpt` trên git chỉ là con trỏ LFS (vài chục byte), phải xoá đi rồi tải file thật. Thử import cả 3 mô hình ở cuối để bắt lỗi thiếu thư viện |
| `vast/ft_probe.py`, `run_decision_gate.sh` | 20 bước đo sau 3 bước khởi động. Cấu hình hết VRAM thì ghi `oom` rồi chạy tiếp. Quy đổi ra giờ/epoch và USD/epoch |
| `vast/measure_inference.py` | Đo VRAM bằng `torch.cuda.max_memory_allocated`, chính xác hơn `nvidia-smi` (vốn tính cả bộ nhớ PyTorch giữ sẵn). Lần lặp đầu là khởi động, không tính |
| `vast/hm_make_pilot.py`, `siglip_zeroshot.py` | Chia tập **theo mã sản phẩm** để tránh rò rỉ dữ liệu. Recall@K: trong K kết quả đầu có ảnh/câu đúng hay không. Câu chữ viết thường, độ dài tối đa 64 token theo hướng dẫn của SigLIP2 |
