# TRẠNG THÁI DỰ ÁN — Phần AI (Virtual Try-On + Fashion Retrieval)

_Cập nhật lần cuối: 2026-11-26 (sắp xếp lại repo theo ai-services/<tên>-service, Dockerfile, eval_sets chỉ còn manifest — mục 53)_

**Đây là file DUY NHẤT và MỚI NHẤT về trạng thái/quyết định của phần AI trong đồ án này.**
Nếu nội dung ở đây khác với `THIET_KE_AI_SERVICES_BAN_CUOI.md` hoặc file
`Đề cương đồ án tốt nghiệp.docx`, hãy ưu tiên theo file này. File này không thay thế đề cương
chính thức, chỉ là nơi theo dõi trạng thái làm việc thực tế.

**Đã đồng bộ (2026-09-16):** cả `THIET_KE_AI_SERVICES_BAN_CUOI.md` và file đề cương `.docx` đã
được cập nhật khớp với mục 2 bên dưới. Bản gốc 26/08 của `THIET_KE_AI_SERVICES_BAN_CUOI.md`
(và đề cương) từng chốt ngược lại: Recommendation (symmetric compatibility model) là đóng góp AI
chính thứ hai, còn fine-tune IDM-VTON nằm trong "Ngoài phạm vi". Cả hai file đã được sửa để khớp
đúng quyết định mới nhất — Virtual Try-On là đóng góp chính, Recommendation là baseline, fine-tune
IDM-VTON là thử nghiệm có điều kiện. Bản gốc trước khi sửa được backup tại
`/tmp/claude-1000/-home-nxhai-Downloads-DoAnTotNghiep/4c323eb0-4228-4edf-9103-f602a2687251/scratchpad/De_cuong_BACKUP_before_AI_scope_update.docx`
(nằm ngoài repo, chỉ tồn tại trong phiên làm việc này — nên lưu lại nơi khác nếu muốn giữ lâu dài).

**(2026-11-02) ĐÃ GIẢI QUYẾT:** người dùng báo đề cương đã được sửa và chấp nhận (mục 42). Lưu ý: file
`Đề cương đồ án tốt nghiệp.docx` trong thư mục này: **(11-07) Claude đã sửa theo trạng thái thật, dạng TRACK CHANGES (tác giả "Claude")** —
DeCo-VTON thay IDM-VTON, phạm vi áo/quần/chân váy (bỏ đầm), vector trong bộ nhớ thay pgvector, SigLIP2 so400m + LoRA chữ + dữ liệu
shop VN, GPU 4060 8 GB, đánh giá SSIM/LPIPS DressCode + chấm mù, thêm 2 tài liệu (DeCo-VTON, DressCode); 22 chỗ sửa. Bản 16/09 gốc: git
history (commit trước 11-07). LƯU Ý: đây là bản Claude dựng lại từ quyết định trong file này, CÓ THỂ khác bản đã nộp và được chấp nhận —
người dùng đối chiếu rồi Accept/Reject từng chỗ trong Word.
(Ghi chú cũ:) **LỆCH LẠI từ 2026-10-04 (chưa đồng bộ, CÓ CHỦ Ý):** người dùng chốt thử đồ cho áo + quần + váy và tạm hoãn
fine-tune trên VITON-HD (mục 10–11), nhưng `THIET_KE_AI_SERVICES_BAN_CUOI.md` và đề cương `.docx` vẫn ghi "chỉ áo,
fine-tune trên VITON-HD". Báo cáo Tuần 1 đã hỏi thầy/cô có cần sửa đề cương không (câu 5.4) → chờ trả lời rồi mới
sửa hai file đó; tạm thời THIET_KE có ghi chú ở đầu file trỏ về đây.

## 1. Mục tiêu chính

- Đồ án tốt nghiệp, ~3 tháng (bắt đầu ~09/09/2026). Người dùng chỉ chịu trách nhiệm **phần AI**;
  đồng đội làm backend/frontend/user/product/order/payment/inventory.
- Hai đóng góp AI đã chốt:
  1. **Virtual Try-On** — đóng góp CHÍNH.
  2. **SigLIP2 fashion retrieval (song ngữ)** — đóng góp THỨ HAI.
- Vai trò AI hỗ trợ (Claude) — **ĐỔI từ 2026-09-28 theo yêu cầu người dùng (thời gian không còn
  nhiều):** Claude ĐƯỢC viết code implementation (script, pipeline, training, evaluation,
  service) và hỗ trợ tối đa. Vẫn giải thích ngắn gọn code làm gì để người dùng hiểu và bảo vệ
  được trước hội đồng.

## 2. Quyết định đã chốt (không tự thay đổi nếu chưa được yêu cầu lại)

- Thứ tự ưu tiên khi thiếu thời gian: **Virtual Try-On > SigLIP2 Retrieval > System Integration
  > Chatbot/LLM > Recommendation baseline**.
- **Virtual Try-On** (cập nhật 2026-10-25):
  - Phạm vi: **áo, quần (kể cả chân váy) và váy/đầm, mỗi lần thử MỘT món** (chốt 2026-10-04, mục 11).
  - **(2026-11-02) Nguyên tắc mới (người dùng):** web là của đồ án nên ĐƯỢC TUỲ Ý chọn loại đồ hỗ trợ, tiêu chí = kết quả
    tốt nhất. **CHỐT (2026-11-02): thử đồ chỉ áo + quần (dài, short) + chân váy, BỎ đầm** (mục 42). API `services/tryon/app.py`
    nhận `product_type` (enum của catalog, mục 48) và trả 400 với DRESS / loại không phải áo-quần-chân váy. Dòng "Phạm vi" ngay trên là lịch sử.
  - **Mô hình nền: DeCo-VTON (ECCV 2026, SD1.5 inpainting 860M), 512×384, 10 bước, CFG 2,5** — chốt 2026-10-15 qua chấm mù v2
    (mục 23–24). IDM-VTON, CatVTON, FastFit, Mobile-VTON đã loại. (Lịch sử IDM-VTON/LoRA ở mục 7–10 chỉ còn để tra lại.)
  - **Model triển khai: CHỈ MỘT ckpt fine-tune của đồ án `runs/wise_ft3/a07`** (đổi 26/10 từ `runs/wise_ft2/a07`, mục 38) (người dùng chốt 2026-10-25, KHÔNG dùng ckpt gốc;
    mục 34). Cách làm: full fine-tune UNet trên ~5.900 cặp ảnh shop châu Á tự crawl + ~25% DressCode (ft3, mục 26–31, 38) rồi trộn trọng số với ckpt
    gốc α = 0,7 (WiSE-FT). Service `services/tryon/` mặc định dùng ckpt này; quần dài (product_type PANTS/JEANS) dùng mask theo dáng (mục 33).
- **RÀNG BUỘC TRIỂN KHAI (người dùng chốt 2026-10-11):** web chạy LOCAL trên laptop RTX 4060 Laptop **8 GB VRAM** (tối đa
  12 GB nếu mượn máy). Thời gian chờ thử đồ: **càng ngắn càng tốt, mục tiêu vài giây**; độ chính xác sẽ cải thiện bằng train.
  → IDM-VTON (16,4 GB) KHÔNG chạy được khi triển khai; mọi model >8 GB bị loại. ⛔ Dừng kế hoạch LoRA cho IDM-VTON (mục 9)
  cho tới khi chọn xong model chạy được trong 8 GB. Train vẫn có thể thuê GPU (Vast); chỉ inference phải vừa 8 GB.
- **Retrieval** (đổi 2026-11-03, người dùng giao Claude chọn cách chính xác nhất — mục 44): fine-tune SigLIP2 **so400m** SONG NGỮ
  trên H&M (~16k ảnh, câu Anh + Việt) + 16 shop VN mới crawl (~16k ảnh), khoá phần ảnh, LoRA phần chữ, train local 8 GB.
  Mức tăng tiếng Việt đến chủ yếu từ dữ liệu shop VN (ablation mục 44); phần H&M giữ + tăng tiếng Anh.
  Model: `runs/siglip/so400m_all/merged`. Đánh giá chính = bộ tiếng Việt `results/siglip_vn/eval_vn.jsonl` (không train trên nó).
  (Cũ: fine-tune trên tập con H&M tiếng Anh, pilot 2 category → mở rộng 15–25k ảnh.)
- **Recommendation**: chỉ là baseline đơn giản (cosine similarity + category rule), KHÔNG phải
  đóng góp nghiên cứu thứ 3.
- **Chatbot**: lớp mỏng, được dùng external LLM API, KHÔNG phải core intelligence. Kiến trúc
  "controlled workflow" (code quyết định luồng, LLM chỉ hiểu ý định + sinh câu trả lời),
  KHÔNG phải AI Agent tự động nhiều bước — quyết định này xuất phát từ lo ngại LLM Agent
  không xác định (non-deterministic), khó bảo vệ trong đồ án.
- **(Chốt 2026-11-05, mục 45)** Còn làm đủ: tìm bằng ảnh, gợi ý tương tự, gợi ý phối kèm, chatbot stylist. LLM chatbot = **OpenAI**.
  Vector sản phẩm lưu **trong bộ nhớ AI service** (không pgvector).
- Cắt bỏ khỏi phạm vi (quá nặng hạ tầng, ít giá trị học thuật cho đồ án): CUDA MPS GPU
  scheduling phức tạp, model registry đầy đủ lifecycle, event sourcing/transactional outbox.
  Thay bằng: lock đơn giản, version tag + active flag, script batch tái tính embedding.
- Hạ tầng GPU: **Vast.ai** (chốt 2026-09-28, xem mục 3). VRAM đã đo thật: inference IDM-VTON 16,4 GB (batch 1),
  fine-tune LoRA r8 batch 4 ~33 GB.

## 3. Giai đoạn hiện tại

- **Đang ở (2026-10-27): Tuần 5/9** (kế hoạch 28/09–29/11). Thử đồ: đã chọn model, crawl + lọc dữ liệu, fine-tune (ft1, ft2, ft3),
  chốt ckpt `runs/wise_ft3/a07`, service chạy được trên 8 GB (~2,1 s/ảnh, VRAM 4,3 GB). Chấm mù cuối GỐC vs ft3_a07 (142 mẫu ảnh mới,
  3 người) XONG: dùng được 63% → 68% (áo 69% → 79%), chưa có ý nghĩa thống kê (mục 40). Báo cáo Tuần 4 đã viết (mục 41).
  **(2026-11-04, Tuần 6) SigLIP2 song ngữ ĐÃ TRAIN XONG (mục 44)**: so400m R@10 tiếng Việt 37,9 → 49,9. Việc kế tiếp: đóng gói
  service tìm kiếm (chỉ phần mã hoá chữ trên GPU/CPU, vector ảnh catalog tính trước) + bàn giao API cho Vinh.
  **(2026-11-05) Service tìm kiếm + gợi ý XONG (mục 45)**: tìm bằng chữ/ảnh, tương tự, phối kèm, thêm/xoá sản phẩm; cổng 8002.
  Việc kế tiếp: bàn giao API cho Vinh; Chatbot stylist (OpenAI, controlled workflow — mục 45); báo cáo quyển.
  **(2026-11-07) Người dùng: làm hết tính năng AI trước (chatbot là tính năng AI cuối cùng còn thiếu); bộ ảnh demo + báo cáo để sau.**
  Đã có: `train_data/products.jsonl` (cấu trúc dữ liệu sản phẩm DO MÌNH QUYẾT ĐỊNH), code chatbot cổng 8003, 100 kịch bản + script đánh giá.
  **(11-07 tối) Chatbot XONG + đã đánh giá** (test 70: Coverage 97,1% vs B2 87,1%, p 0,016; robustness 0 id xấu hiển thị — mục 46; chạy lại 11-10 với hệ thống hiện tại: 97,1% vs B2 82,9%, p 0,0063 — mục 48).
  (11-07 khuya) ĐÃ SỬA lọc giá: chatbot xếp hạng cả catalog rồi mới lọc (mục 46 lỗi a). Chính sách bản 2 (theo IVY moda) + ghi chú xu hướng Thu Đông
  2026 có nguồn qua get_policy(xu_huong) — mục 46. Còn mở: bàn giao API cho Vinh; ảnh demo; báo cáo quyển.
  **(11-10) Rà soát repo backend của Vinh + làm gọn service AI; CHỐT phương án A** (catalog-service nạp 6.116 sp của nhóm AI,
  giữ nguyên id; API AI nhận thẳng enum ProductType/Gender của catalog) — mục 48.
  **(11-14) Ghép nối vào repo Vinh (nhánh local `ai-integration`, CHƯA commit):** route gateway `/api/v1/ai/**`, frontend storefront
  (thử đồ, tìm kiếm AI chữ + ảnh, tương tự/phối cùng, chatbot). Mua hàng sp AI chạy trọn luồng. (Cũ: ufw chặn container → host — mục 50.)
  **(11-17) ufw đã mở → chạy thử trọn 4 tính năng AI trên web thật qua :8083: PASS, có ảnh chụp (mục 51).** Nhánh `ai-integration` vẫn
  CHƯA commit; main của Vinh có thêm 9 commit, không xung đột.
  **(11-18) Đã sửa nốt dữ liệu catalog và ca kiểm tra còn thiếu (mục 52):** ảnh cận/nhiều món, loại sản phẩm sai, vector/index/seed;
  E2E web 12/12 PASS gồm fallback tìm kiếm và thử đồ áo + quần + chân váy. Phần kỹ thuật AI + tích hợp đã chốt; còn người dùng commit
  nhánh `ai-integration`, đóng gói bàn giao và viết báo cáo quyển.
  Chi tiết mới nhất: mục 5, các mục 23–39.
  (Các dòng bên dưới là lịch sử giai đoạn đầu, giữ để tra lại.)
- Đã viết xong giáo trình 12 bài vào `IDM_VTON_LEARNING_GUIDE.md` (không có code), mỗi bài có
  câu hỏi tự kiểm tra.
- **HOÀN THÀNH giai đoạn lý thuyết (2026-09-28).** `knownledge.txt` đã có đủ 53 câu + 3 câu
  Final self-check. Claude đã bổ sung/sửa đáp án cho các lỗ hổng dưới đây (người dùng nên đọc
  lại các câu này trước khi bảo vệ). Các lỗ hổng đã được sửa trong file:
  - Q15: chưa nêu vai trò skip connection (down→up) trong việc giữ chi tiết.
  - Q17: GarmentNet hợp nhất vào TryonNet qua **self-attention** (nối feature), không phải
    cross-attention; chỉ IP-Adapter (và text) đi qua cross-attention.
  - Q19: thiếu vế "tại sao GarmentNet phải là mạng riêng".
  - Q26/Q49: thiếu lý do rank nhỏ → ít tham số train → gradient + optimizer state nhỏ → ít VRAM.
  - Q35: ví dụ trùng với ví dụ "ảnh mờ" trong giáo trình (đề yêu cầu ví dụ khác).
  - Q44: chưa chỉ đúng bước tiền xử lý live (parsing/DensePose tính trực tiếp) và bắt đầu từ
    noise thuần — đều không có tương đương khi train.
  - Q45: thiếu giải thích từng thành phần vì sao không cần đặc thù thời trang.
  - Q48: thiếu bỏ bước warm-up và công thức số bước/epoch = số mẫu / batch size.
  - Q52: ablation bỏ GarmentNet không phải ablation cho *phần fine-tune* (VD tốt hơn: LoRA rank
    4 vs 16, hoặc fine-tune với 25% vs 100% dữ liệu train).
  - Q51/Q53: thiếu vế "vì sao" (vì sao đặt giả thuyết trước; vì sao failure analysis dễ bảo vệ).
  - Đã xoá các chú thích "IDM_VTON_LEARNING_GUIDE" còn sót trong file.
- **Hạ tầng GPU đã chốt (2026-09-28): Vast.ai** (Linux, SSH, dữ liệu giữ khi Stop, có A100 80GB
  cho fine-tune). Baseline: RTX 4090/3090/A6000 (≥24GB, RAM ≥32GB, disk ≥80–150GB). KHÔNG thuê
  RTX 50xx (torch 2.0.1 không hỗ trợ). Thanh toán bằng thẻ MB Bank (JCB Hybrid hoặc Visa).
  Đã so sánh và loại: EzyCloudX (Windows, xoá dữ liệu mỗi phiên), Clore.ai (chỉ crypto),
  Colab/Kaggle free (T4 16GB < 18GB cần cho inference).
- **Đã viết script baseline (2026-09-28)** trong `scripts/vast/`: `push_data.sh` (chạy ở máy
  local; ĐÃ XOÁ 2026-10-07, thay bằng `get_vitonhd.sh`, mã cũ còn trong `BAO_CAO_BASELINE_VTON.md`), `setup_env.sh`, `run_eval.sh` (N=10 chạy thử; `N=all` baseline đủ 2.032 mẫu, paired,
  1024×768, 30 steps, seed 42, guidance 2.0, batch 2 → tự hạ batch 1 nếu OOM),
  `compute_metrics.py` (SSIM torchmetrics + LPIPS AlexNet, VRAM đỉnh, giây/ảnh). Môi trường
  ghim đúng environment.yaml gốc (torch 2.0.1 cu118, diffusers 0.25.0, transformers 4.36.2) +
  `huggingface_hub<0.26`. `compute_metrics.py` đã test local; phần GPU **chưa chạy thật**.
- Trọng số `yisol/IDM-VTON` ~28 GB (unet .bin 12 GB, unet_encoder 10 GB); file caption
  `vitonhd_test_tagged.json` có sẵn trong repo IDM-VTON.
- **Đã tải và giải nén dataset VITON-HD (2026-09-17)** vào `zalando-hd-resized/` (5,5 GB; file
  zip gốc `zalando-hd-resized.zip` 4,9 GB vẫn còn trong thư mục). Đã kiểm tra đủ:
  - `train/`: 11.647 mẫu × 11 thư mục (`image`, `cloth`, `cloth-mask`, `agnostic-v3.2`,
    `agnostic-mask`, `image-densepose`, `image-parse-v3`, `image-parse-agnostic-v3.2`,
    `openpose_img`, `openpose_json`, `gt_cloth_warped_mask`).
  - `test/`: 2.032 mẫu × 10 thư mục (như train, không có `gt_cloth_warped_mask`).
  - `train_pairs.txt`, `test_pairs.txt`. Tổng số file khớp với số entry trong zip.
- `THIET_KE_AI_SERVICES_BAN_CUOI.md` và file đề cương `.docx` đã được cập nhật (2026-09-16) để
  khớp với mục 2 — không còn là việc cần làm.

## 4. Chưa xác định / cần người dùng bổ sung

(cập nhật 2026-10-27)
- (ĐÃ XONG 2026-10-29) Chấm mù CUỐI — kết quả ở mục 40.
- **Dữ liệu sản phẩm của web = dataset tự crawl của người dùng** (ảnh sản phẩm trải phẳng lấy luôn từ đó). Trường cho API thử đồ
  suy ra từ dữ liệu có sẵn, KHÔNG cần AI sinh: `pairs_final_all.jsonl` có `norm_cat` (upper/lower/dress) + `sub` (pants/skirt/shorts,
  lấy từ tên/danh mục) → category = norm_cat; kind = sub (shorts → kind=pants); hem = maxi nếu sub = pants, mini nếu shorts.
  Lưu ý: sản phẩm đã dùng để TRAIN không được dùng làm số đánh giá cuối (còn 2.580 cặp sản phẩm chưa train: áo 1.929, quần 532,
  chân váy 87, short 30, đầm chỉ 2).
- (ĐÃ XONG 2026-11-02: đề cương sửa đã được chấp nhận, mục 42) Câu hỏi chờ GVHD (báo cáo Tuần 2–3 mục 5): có cần sửa đề cương khi đổi IDM-VTON → DeCo-VTON; phạm vi áo/quần/đầm, không đồ
  truyền thống; cách đánh giá có cần thêm người chấm độc lập.
- (ĐÃ XONG 2026-10-29) Báo cáo Tuần 4 + sửa Tuần 2–3 — mục 41. Người dùng cần xác nhận các ô trạng thái chưa rõ (mục 41).
- Bộ ảnh demo chọn sẵn mỗi loại (được chọn seed đẹp nhất, báo cáo phải ghi rõ).
- (ĐÃ XONG, giữ để tra: chấm mù v2 → DeCo; không thêm model mới; định vị = luxury châu Á cả nam và nữ — mục 25; GPU đích = laptop 8 GB.)
- (Cũ, đã giải quyết) Điểm chấm mù ảnh đời thường (`results/compare/blind/`); có thêm model mới vào so sánh không (mục 20).
- **(2026-10-12) NGƯỜI DÙNG CHỐT định vị: luxury thanh lịch, hot trend 2026, thương hiệu Việt Nam + châu Á.** GVHD đã cho phép
  crawl mọi nguồn (không cần xét bản quyền). Còn chờ: chọn 2–3 trang để crawl thử (mục 21). (Ghi chú cũ bên dưới:)
  (cũ) Định vị phong cách sản phẩm của web (luxury vs phổ thông vs công sở/cao cấp VN) — người dùng đang cân nhắc;
  Claude đề xuất "thời trang công sở – thanh lịch, tầm trung–cao cấp" (lý do: giá trị thử đồ cao hơn đồ chợ, đồ ít chi tiết rối
  hơn đồ luxury nên hợp model nhanh 8 GB, giữ được dữ liệu/mô tả tiếng Việt). Lưu ý: DressCode (nguồn train chính) vốn là ảnh
  YOOX/Net-a-Porter (luxury). Đổi định vị khác đề cương (đồ VN phổ thông tầm trung) → cần hỏi GVHD.
- **(2026-10-11) Kế hoạch chạy thử 8 ứng viên đo latency/VRAM cho áo/quần/váy** (mục 5b file khảo sát) — chờ chốt GPU đích
  (RTX 4090 hay H100), danh sách model, ngưỡng thời gian chờ. Câu hỏi size chật/rộng (mục 5c): đề xuất gợi ý size theo bảng
  size (không sinh ảnh); FitVTON chỉ là thí nghiệm phụ — chờ người dùng chốt (mở rộng phạm vi).
- (ĐÃ XONG 2026-11-02: đề cương sửa đã được chấp nhận, mục 42) **Thầy/cô trả lời 4 câu ở mục 5.4 báo cáo Tuần 1** (có cần sửa đề cương khi đổi/bổ sung mô hình và phạm vi
  áo/quần/váy không; dùng ảnh shop có ghi nguồn được không).
- Cấu trúc dữ liệu sản phẩm thống nhất với bạn Vinh (tên, loại, màu, mô tả tiếng Việt, giá, nguồn).
- (ĐÃ XONG 2026-11-04: dùng ~16k ảnh H&M bản HF, mục 44) Kích thước tập con H&M cuối cùng cho SigLIP2.
- Còn quyền truy cập GPU qua trường/lab hay không (hiện chỉ thuê Vast.ai).
- (Đã rõ: fine-tune LoRA khả thi về VRAM/chi phí — decision gate 2026-10-03; VRAM/thời gian đã đo thật.)

## 5. Bước tiếp theo

1. ~~Trả lời 53 câu tự kiểm tra vào `knownledge.txt`~~ — xong 2026-09-28.
2. ~~Bổ sung lỗ hổng + 3 câu Final self-check~~ — xong 2026-09-28 (Claude viết đáp án).
3. **ĐANG LÀM (2026-09-28):** máy Vast H100 SXM New Jersey (m:151400, instance 53222186,
   `ssh -p 22501 root@162.243.45.133`, $2,708/h, hạn 27 ngày, disk 109 GB). Smoke test 10 mẫu
   OK: 4,96 s/ảnh, VRAM đỉnh 25,6 GB (batch 2 → RTX 4090 24GB sẽ phải batch 1), SSIM 0,898,
   LPIPS 0,080; ảnh giữ tốt họa tiết/khuôn mặt. Baseline đủ 2.032 mẫu đang chạy trong tmux
   `base` (ước ~2,8 h), kết quả ở `/workspace/results/paired_nall/`. Nhớ rsync về
   `results/` rồi Stop máy. Smoke results đã tải về `results/paired_n10/`.
   **Máy bị thermal throttling** (86–90°C, clock 345–960 MHz, lý do 0x20) → thực tế ~7,75 s/ảnh,
   baseline ~4,4 h thay vì 2,8 h.
   **So sánh model (để bảo vệ lựa chọn IDM-VTON):** CatVTON (scripts `setup_catvton.sh`,
   `catvton_infer.py`, `run_catvton.sh`, `queue_compare.sh` (đã xoá 2026-10-07, dùng một lần)), cùng `compute_metrics.py`, mỗi model
   dùng thông số mặc định của tác giả, CatVTON không `--repaint`. Checkpoint VITON-HD của CatVTON
   train ở 512×384 → so ở 512×384 (`--size 384 512`); tuỳ chọn thêm checkpoint `mix` 1024×768
   (`RUN_MIX=1`). Smoke 10 mẫu @512: IDM-VTON SSIM 0,906 / LPIPS 0,060 vs CatVTON 0,873 / 0,086;
   ảnh: IDM giữ họa tiết, texture óng, nhãn nhỏ tốt hơn. tmux `queue` tự chạy CatVTON đủ 2.032
   mẫu sau khi `base` xong. Lưu ý: các paper khác báo CatVTON/StableVITON > IDM-VTON về metric
   (khác protocol) → phải dựa vào kết quả tự đo.
   **Báo cáo đầy đủ (cách chạy + code + kết quả + phân tích lỗi): `BAO_CAO_BASELINE_VTON.md`.**
   **KẾT QUẢ BASELINE (xong 2026-09-28 22:42 UTC, đã tải hết về `results/`):**
   - IDM-VTON 2.032 mẫu paired @1024×768: SSIM 0,8631, LPIPS 0,1017, 7,55 s/ảnh (máy bị
     throttle; không throttle ~5 s). VRAM thật 25,6 GB (con số 33,4 GB trong metrics.json bị
     cộng lẫn các tiến trình chạy song song).
   - So @512×384: IDM-VTON SSIM 0,8697 / LPIPS 0,0820 vs CatVTON (vitonhd ckpt) 0,8289 / 0,1122.
     IDM tốt hơn ở 98,4% ảnh (SSIM) và 96,0% ảnh (LPIPS). CatVTON nhanh hơn (1,51 s/ảnh @512) và
     nhẹ hơn (7,7 GB VRAM). CatVTON mix @1024 chưa chạy (cần thêm tiền).
   - Failure cases IDM tệ nhất (LPIPS): 04611 chữ/logo nhỏ bị méo; 12818 áo nhiều lớp (cardigan
     ngoài, áo trong là cloth) → model bỏ lớp ngoài; 10380 ảnh chụp từ sau lưng → vẽ họa tiết mặt
     trước lên lưng. Dùng cho phần phân tích lỗi.
   **SigLIP2 pilot (2026-09-28):** người dùng chọn T-shirt + Trousers. `hm_make_pilot.py` →
   8.004 ảnh (train 6.302 / val 863 / test 839), chia theo product_code (không leak), text =
   "<màu> <tên>. <mô tả>". H&M zip 28,7 GB + pilot ở `/workspace/hm/` trên máy Vast; Kaggle token
   ở `~/.kaggle/access_token` trên máy Vast (không lưu trong repo). Zero-shot (`siglip_zeroshot.py`,
   lowercase + max_length 64), TEST text→image R@1/5/10: base-256 35,3/65,8/76,8;
   large-256 37,3/67,2/78,9; so400m-384 40,6/72,2/82,2. Kết quả + pilot.csv ở
   `results/siglip_zeroshot/`. Chưa có truy vấn tiếng Việt. Disk máy Vast còn ~22 GB.
   Quy trình gốc: thuê Vast.ai → `push_data.sh` → `setup_env.sh` → `run_eval.sh` (10 mẫu) →
   kiểm tra ảnh + VRAM + giây/ảnh → `N=all` cho baseline → so SSIM/LPIPS với bài báo IDM-VTON.
4. (Cũ) Sau khi lý thuyết vững: bắt đầu Tuần 1 của roadmap — chốt hạ tầng GPU, chạy pretrained
   IDM-VTON, đo VRAM/thời gian thật, chọn pilot subset H&M. (VITON-HD đã tải xong ở máy local;
   còn phải đưa lên môi trường GPU sẽ dùng — Colab/RunPod.)
5. **(2026-09-29) Kế hoạch chi tiết 9 tuần (28/09–29/11/2026), đồng bộ theo lịch của thành viên
   Backend/Frontend, đã được lập tại `KE_HOACH_THUC_HIEN_AI_9_TUAN.md`.** File đó chia việc theo
   từng tuần (Khảo sát & Nghiệp vụ / Xây dựng Hệ thống / Báo cáo quyển / Ghi chú rủi ro) và nêu
   4 việc chưa ai trong nhóm nhận (backend Reviews/Wishlist, phạm vi quyền Nhân viên, dữ liệu demo
   thật, slide thuyết trình tổng thể).
   **Lưu ý khi đọc:** kế hoạch đó lập trước khi biết kết quả baseline/pilot ở mục 3 phía trên —
   thực tế đã chạy nhanh hơn dự kiến (baseline IDM-VTON đủ 2.032 mẫu + pilot SigLIP2 zero-shot đã
   xong ngày 2026-09-28, tức phần lớn việc dự kiến Tuần 1 coi như đã hoàn thành). Phiên sau nên
   đối chiếu và đánh dấu lại các mục đã xong trong file kế hoạch thay vì làm lại từ đầu.
   → **FID/KID xong (2026-09-30)**, `scripts/compute_fid.py` (clean-fid, CPU local), paired:
   IDM @1024 FID 6,11 / KID×1000 1,11; @512 IDM 6,21 / 1,16 vs CatVTON 11,51 / 7,17. Đã cập nhật
   `BAO_CAO_BASELINE_VTON.md` + bảng trong `DAT_VAN_DE_VIRTUAL_TRYON.md`.
   → **Đã đối chiếu (2026-09-29):** Tuần 1 xong gần hết; còn FID + đo lặp VRAM/thời gian bằng
   `torch.cuda.max_memory_allocated`. Pilot H&M của Tuần 2 đã xong trước. Đã ghi chú trong file
   kế hoạch: IDM-VTON không có "module warping" (cụm từ trong kế hoạch Tuần 1 nên sửa).
   → **Đã sửa (2026-10-01):** bỏ cụm "module warping" khỏi `KE_HOACH_THUC_HIEN_AI_9_TUAN.md`
   (Tuần 1) và bổ sung mục giải thích "Về việc không có module warping riêng" vào
   `DAT_VAN_DE_VIRTUAL_TRYON.md` mục 4 — so sánh với VITON/CP-VTON/VITON-HD/HR-VITON (warping
   tường minh bằng TPS/optical flow) và dẫn bằng chứng từ paper + code (`unet_hacked_garmnet.py`
   đoạn liên quan "warp" bị comment, không dùng). Đóng vai trò ưu điểm khi bảo vệ: tránh lỗi méo
   trang phục do warping tính sai ở tư thế khó.
   → **Đã sửa (2026-10-01):** câu so tốc độ IDM-VTON vs CatVTON ("~5 lần") trong
   `DAT_VAN_DE_VIRTUAL_TRYON.md` và `BAO_CAO_BASELINE_VTON.md` — ghi rõ hai model đo ở độ phân
   giải khác nhau (1024×768 vs 512×384, gấp 4 lần điểm ảnh) và GPU bị quá nhiệt, nên không phải
   so sánh tốc độ ngang hàng.

6. **(2026-10-03) Báo cáo tiến độ Tuần 1 (Word): `BAO_CAO_TIEN_DO_TUAN_1.docx`** (3 trang, gửi GVHD).
   **(2026-10-04) Đã viết lại bản cuối** (6 trang, cùng tên file; bản 03/10 đổi tên thành
   `BAO_CAO_TIEN_DO_TUAN_1_ban_cu_03-10.docx`): thêm bối cảnh cho GVHD (IDM-VTON, VITON-HD, chỉ số),
   đo inference torch.cuda, decision gate, chuẩn bị LoRA, mục 5 lệch miền dữ liệu + 4 câu xin ý kiến
   GVHD. Kế hoạch Tuần 2 trong báo cáo viết theo đề xuất ở mục 10 (bộ test thực tế + pipeline tiền xử lý)
   — người dùng chưa chốt mục 10. Script dựng file: `build_report.js` (scratchpad phiên, không lưu repo).
   **(2026-10-04, lần 2) Cập nhật lại** theo mục 11 (8 trang): phạm vi áo/quần/váy mỗi lần một món, mục 5.2
   khảo sát model + shortlist 3 model, 5.3 kiểm chứng bằng chấm mù, 5.4 câu hỏi GVHD (bỏ câu "giới hạn áo";
   thêm câu có cần sửa đề cương nếu đổi model nền), kế hoạch Tuần 2 mới, mục 9 tài liệu tham khảo.
7. **(2026-10-03) Script decision gate đã viết** (đã chạy — xem mục 8) (`scripts/vast/`):
   - `push_train_subset.sh` (local → Vast, 200 mẫu train ~61 MB), `run_decision_gate.sh` (tmux),
     `ft_probe.py` (đo fine-tune), `measure_inference.py` (đo lặp inference bằng torch.cuda —
     việc còn lại của Tuần 1).
   - Phát hiện khi đọc `train_xl.py` gốc: nó train lại từ SDXL inpainting + IP-Adapter (mở rộng
     conv_in 9→13 kênh), KHÔNG fine-tune từ checkpoint đã phát hành; GarmentNet bị đóng băng; có
     lỗi `global_step` tăng 2 lần/bước. `ft_probe.py` vì vậy nạp thẳng `yisol/IDM-VTON` (đã có
     conv_in 13 kênh + Resampler trong `encoder_hid_proj`), dùng lại `VitonHDDataset` + công thức
     loss của `train_xl.py`; unet fp32 + autocast bf16; gradient checkpointing.
   - Kiểm tra local (CPU, UNet trên thiết bị meta): **up-block attention = 1.288M tham số (43%
     UNet)** — không phải "phần nhỏ"; **LoRA r8 = 11,6M (0,39%)**, 560 lớp, chỉ trong
     down/mid/up (đã sửa để không gắn vào Resampler). Shape batch của dataset đã kiểm tra khớp.
   - Đã thêm biện pháp cho checkpoint kiểu reentrant (bật requires_grad cho input) + tự kiểm tra
     `params_with_grad_fraction` (phải = 1.0).
   - Cấu hình đo: inference b1/b2 (3 lần lặp × 8 ảnh); up-block b1/b2/b4; LoRA r8 b1/b2/b4;
     full b1/b2 (Adam 8-bit). Ước tính ~30–40 phút H100 (~$1,5–2).
8. **(2026-10-03) ĐÃ CHẠY decision gate** — máy Vast MỚI (máy cũ 53222186 bị người khác chiếm GPU,
   không Start được): H100 80GB HBM3 SXM, instance 53964775, `ssh -p 30609 root@45.135.56.10`,
   $2,164/h, driver 560.35.03. Kết quả: `results/decision_gate/` (*.json, gate.log, pip_freeze.txt).
   - Lỗi môi trường đã sửa (đã đưa vào script): venv uv thiếu `setuptools` (triton cần); bitsandbytes
     cần `libcusparse.so.11` → cài `nvidia-cusparse-cu11` + LD_LIBRARY_PATH; **torch 2.0.1 trên H100:
     backward của mem-efficient SDPA lỗi** ("GET was unable to find an engine"/illegal instruction)
     → `ft_probe.py` tắt mem-efficient, dùng flash (kiểm chứng: đủ gradient, 0,81 s/bước).
   - Inference (torch.cuda, 3 lần lặp × 8 ảnh, 1024×768, 30 bước): **b1 4,455 ± 0,039 s/ảnh, VRAM
     đỉnh 16,39 GB; b2 3,647 ± 0,061 s/ảnh, 20,09 GB**; GPU 54–57°C, 1980 MHz (không throttle).
   - Fine-tune (20 bước đo sau 3 warmup, 200 mẫu train, 1024×768, grad ckpt, bf16; epoch = 11.647
     cặp; giá $2,164/h). Không cấu hình nào OOM, mọi cấu hình params_with_grad_fraction = 1,0,
     data_wait ≈ 0:
     | Cấu hình | Tham số train | VRAM đỉnh alloc/reserved | s/bước | giờ/epoch | $/epoch |
     |---|---|---|---|---|---|
     | up-block b1 / b2 / b4 | 1.288M | 43,4 / 43,7 / 46,3 (res. 54,6) GB | 0,87 / 0,97 / 1,49 | 2,82 / 1,57 / **1,21** | 6,11 / 3,41 / **2,61** |
     | LoRA r8 b1 / b2 / b4 | 11,6M | 22,7 / 26,2 / **33,0** (res. 37,2) GB | 1,16 / 1,13 / 1,58 | 3,74 / 1,83 / **1,28** | 8,09 / 3,96 / **2,77** |
     | full Adam8bit b1 / b2 | 2.991M | 38,9 / 42,1 GB | 1,11 / 1,17 | 3,59 / 1,89 | 7,76 / 4,10 |
   - Lưu ý khi diễn giải: loss 20 bước không có ý nghĩa (timestep ngẫu nhiên); vì bật requires_grad
     cho input nên up-block vẫn backward qua cả UNet (không rẻ hơn về tính toán); giờ/epoch chưa
     tính lưu checkpoint/đánh giá. LoRA b4 (33 GB) vừa GPU 48 GB (A6000/L40S) → có thể rẻ hơn;
     up-block b4 (reserved 54,6 GB) cần GPU 80 GB.
   - **Kết luận đề xuất (CHỜ người dùng chốt): GO** — fine-tune khả thi về VRAM và chi phí
     (~1,2–1,3 h ≈ $2,6–2,8/epoch trên H100). Đề xuất hướng chính LoRA r8 b4 (checkpoint ~46 MB, ít
     rủi ro quên kiến thức, chạy được trên GPU 48 GB); up-block làm so sánh nếu còn thời gian.
9. **(2026-10-04) Đã chuẩn bị xong (ở máy local, KHÔNG tốn GPU) cho lần train LoRA thật — CHƯA chạy GPU.**
   Người dùng bảo "làm mục tiếp theo" sau decision gate → hiểu là GO theo đề xuất LoRA r8 b4.
   Máy Vast 53964775/53222186: người dùng tự Destroy (Stop vẫn tính phí ổ đĩa).
   - Dataset: `check_dataset.py` → local đủ 11.647 cặp train (46.588 file) + 2.032 cặp test (8.128 file),
     0 thiếu, 0 sai kích thước 768×1024. Caption có cho 10.645/11.647 áo train (91,4%), 1.874/2.032 test
     (92,2%); thiếu thì VitonHDDataset gốc dùng chữ "shirts".
   - Nguồn dữ liệu cho máy Vast: HF `zhengchong/VITON-HD` (tar 5,3 GB, SHA-256 9203…88e6, khớp LFS oid).
     Đã tải về local và so MD5: 4 thư mục cần dùng + 2 file pairs **giống hệt 54.716/54.716 file** →
     `get_vitonhd.sh` tải thẳng trên Vast (~1–2 phút) thay vì upload từ nhà.
   - train_xl.py gốc (kiểm lại): lr 1e-5 cố định, không lr scheduler, không drop điều kiện (CFG), không
     noise offset/SNR; prediction_type = epsilon (target = nhiễu) → khớp ft_probe/train_lora.
   - Script mới: `lora_utils.py` (gắn/lưu/nạp/gộp LoRA, báo lỗi nếu tên lớp không khớp),
     `train_lora.py` (train_step giống ft_probe; lr 1e-4 — mức thường dùng cho LoRA, khác 1e-5 của full
     fine-tune gốc; lưu lora_epochN.safetensors mỗi epoch, state.pt mỗi 500 bước để tự tiếp tục, dừng nếu
     loss NaN), `idm_infer_lora.py` (bọc inference.py gốc, gộp LoRA vào TryonNet), `run_eval.sh` thêm
     biến LORA, `get_vitonhd.sh`, `run_train_lora.sh` (chạy thử 20→30 bước + kiểm tra tự tiếp tục +
     sinh 4 ảnh, rồi train EPOCHS=3, rồi đánh giá N_EVAL=all). `setup_env.sh` thêm mkdir.
   - Đã kiểm tra local trên UNet thật: LoRA 11,61M tham số (1.120 tensor, 0 trong encoder_hid_proj), file
     44,5 MB; nạp + gộp ở fp16 khớp W+BA (sai số 6e-5), output lớp khớp (2e-3 / độ lớn ~4), không cộng 2
     lần, file thiếu khoá bị báo lỗi. CHƯA kiểm tra được vòng train (cần GPU ≥ 40 GB) → bước chạy thử
     đầu `run_train_lora.sh` lo phần này (~5–8 phút).
   - Ước tính H100 $2,164/h: setup+data ~6 ph, chạy thử ~8 ph, train 3 epoch ~3,8 h, đánh giá 2.032 ảnh
     ~2,1 h → **~6,1 h ≈ $13**. Rẻ hơn: EPOCHS=2 (~$10) hoặc N_EVAL nhỏ hơn.
   - Quy trình lần thuê tới: rsync `scripts/vast/` → `/workspace/scripts/`; `setup_env.sh` →
     `get_vitonhd.sh` → tmux `run_train_lora.sh`; xong tải `results/lora_*` + `/workspace/lora/*.safetensors`,
     train_log.csv về; FID tính ở local bằng `compute_fid.py`; Destroy máy.
   - **Bổ sung (2026-10-04, người dùng đồng ý): tập validation + chấm sau từng epoch.**
     `make_val_split.py` tách 200 cặp train (seed 42) làm val, train trên 11.447 cặp còn lại (0 ảnh người
     trùng; val dựng bằng symlink nên inference.py/run_eval.sh đọc như tập test). `run_train_lora.sh` mới:
     chạy thử → chấm val epoch 0 (model gốc) → train từng epoch + chấm val → chọn epoch LPIPS val thấp
     nhất trong các epoch LoRA (FID/KID không tin được với 200 ảnh) → chấm test đủ 2.032 ảnh 1 lần duy nhất.
     `results/val/summary.json` ghi rõ `lora_beats_base_on_val`. Chạy lại (SKIP_SMOKE=1) thì bỏ qua phần
     đã xong. `run_eval.sh` thêm `DATA`, `OUT_DIR`. train_lora seed theo global_step khi chạy tiếp.
   - **Sửa `check_dataset.py`:** chế độ paired dùng `cloth/<tên người>.jpg` (c_name = im_name), không phải
     cột 2 của *_pairs.txt (cột 2 = áo khác, chỉ cho unpaired; train_pairs 11.646/11.647 dòng khác tên).
     Nay kiểm cả hai; vẫn 0 thiếu (train 58.235 file, test 10.160 file).
   - Đã kiểm tra local: tách val trên dữ liệu thật (chạy 2 lần cho kết quả giống nhau); VitonHDDataset gốc
     đọc train split 11.447, VitonHDTestDataset gốc đọc val 200 (caption từ file train, 17/200 dùng
     "shirts"), shape đúng; chạy toàn bộ `run_train_lora.sh` với train/eval giả lập: thứ tự, tự tiếp tục,
     bỏ qua phần đã xong, chọn epoch đều đúng.
   - Ước tính mới (H100 $2,164/h): ~7 h ≈ **$15** (thêm ~1 h cho 4 lần chấm val). EPOCHS=2 → ~$11.
10. **(2026-10-04) TẠM HOÃN fine-tune — CHỜ người dùng chốt. Lý do: lệch miền dữ liệu (domain shift).**
    Người dùng chỉ ra (Claude lẽ ra phải cảnh báo từ trước): VITON-HD = người mẫu Zalando chủ yếu nữ
    châu Âu, ảnh studio nền trắng, CHỈ áo thân trên; web thật = người Việt, ảnh điện thoại, nền/tư thế tự do,
    nhiều loại đồ. IDM-VTON đã train trên chính VITON-HD → fine-tune thêm khó giúp web, có thể làm model
    "hẹp" lại; tập val cũng là VITON-HD nên không phát hiện được tụt chất lượng trên ảnh thật.
    Đề xuất (chờ chốt): (1) bộ test thực tế nhỏ — 30–50 ảnh người Việt (có đồng ý) + 20–30 ảnh sản phẩm
    của web — chỉ để đánh giá, không train; (2) pipeline tiền xử lý ảnh thật (human parsing, openpose,
    densepose — có sẵn trong repo IDM-VTON; web bắt buộc cần); (3) chạy model gốc trên bộ đó (~$1–2) xem
    lỗi thực tế; (4) rồi mới quyết định: fine-tune VITON-HD chỉ như thí nghiệm học thuật (có thể 1–2 epoch),
    hay cần dữ liệu đúng miền (ghép cặp, khó thu trong thời gian còn lại; xem lại phần customization
    trong paper IDM-VTON). LoRA là file riêng → web luôn có thể dùng model gốc. Hỏi Vinh nguồn ảnh sản
    phẩm (lưu ý bản quyền nếu lấy trên mạng).
11. **(2026-10-04) NGƯỜI DÙNG CHỐT: Thử đồ ảo cho cả ÁO và QUẦN.** Người dùng sẽ tự gom ảnh thực tế từ
    mạng, dùng làm luôn database sản phẩm của web (và làm bộ test thực tế).
    - **Phát hiện quan trọng (đã kiểm chứng):** checkpoint `yisol/IDM-VTON` CHỈ train trên VITON-HD (paper:
      "We train our model on VITON-HD training dataset"); trên DressCode chỉ đánh giá upper body. Code có
      sẵn đường chạy quần (`inference_dc.py --category lower_body`, `gradio_demo/utils_mask.py`
      `get_mask_location(..., 'lower_body', ...)`) nhưng model CHƯA TỪNG học quần → chất lượng quần chưa biết.
    - Phương án cho quần (chờ thí nghiệm nhỏ): IDM-VTON lower_body (zero-shot) vs CatVTON checkpoint `mix`
      (đã có trong `setup_catvton.sh`, RUN_MIX=1, chưa chạy) vs fine-tune IDM-VTON trên DressCode lower_body
      (DressCode phải xin license — tốn thời gian chờ). Fine-tune DressCode lower_body nếu cần thì có mục
      đích rõ (mở rộng loại đồ) — khác với fine-tune VITON-HD (mục 10).
    - Đề xuất: gom lô nhỏ trước (~10 quần + ~10 áo + ~10–15 ảnh người toàn thân) → chạy cả hai model (~$1–2)
      → chọn model cho quần → rồi mới gom đủ database.
    - **(2026-10-04) Người dùng chốt: mỗi lần thử MỘT món — áo HOẶC quần HOẶC váy** (không thử cả bộ).
    - **Khảo sát model (2026-10-04)** — số liệu DressCode theo từng loại (FID↓ trên/dưới/váy), trích Table 5 paper
      FastFit (arXiv 2508.20586, tác giả cùng nhóm CatVTON → có thể thiên vị; IDM VITON-HD FID của họ 6,112 khớp
      số tự đo 6,11): IDM-VTON 11,23/11,79/17,51; CatVTON 7,85/8,61/8,95; OOTDiffusion 9,59/19,66/14,85;
      Leffa 11,25/19,68/13,39; FitDiT 8,09/24,51/7,23; FastFit 6,84/7,13/7,59.
      Shortlist để tự kiểm chứng: **IDM-VTON** (hiện tại), **CatVTON-mix** (1024×768, <8 GB, demo có AutoMasker
      SCHP+DensePose với cloth_type upper/lower/overall — đã xác nhận trong app.py/cloth_masker.py, CC BY-NC-SA),
      **FastFit-SR-1024** (HF zhengchong/FastFit-SR-1024, SD1.5 inpainting, train DressCode-MR, ~1,2 s/ảnh,
      ~7 GB, FastFit Non-Commercial License, AutoMasker sửa đổi + DWPose). Loại: FitDiT (quần kém, SD3 nặng),
      Leffa/OOTDiffusion (quần kém; OOTD DressCode chỉ 512×384), Tstars-Tryon (không phát hành trọng số),
      JCo-MVTON (chưa xác minh được việc phát hành).
    - Hệ quả: quyết định "IDM-VTON làm nền" (mục 2) cần xem lại cho quần/váy — chờ thí nghiệm trên lô ảnh thật
      (so 3 model, chấm mù). Kết quả baseline VITON-HD vẫn là bằng chứng cho áo.
12. **(2026-10-04) Người dùng đề xuất dataset `Nhat-Quang/VN_Fashion_data` (HF) làm database web.** Kiểm tra qua
    HF API (CHƯA xem được nội dung): gated manual (phải xin quyền, README cũng bị khoá); tạo 2026-05-30, 13 lượt
    tải; không khai báo license; 5.618 ảnh `custom/catalog/images/item_custom_XXXXX.webp` (≈ **1 ảnh/sản phẩm**)
    + `catalog_metadata.parquet`; raw JSON cào từ shop: yody 2.682, aristino 1.731 (đồ nam), canifa 787,
    rubies 3, dirtycoins 2 → nghi lệch về đồ nam, **váy có thể rất ít**; `custom/body/images` rỗng (không có ảnh
    người). Rủi ro chính: ảnh duy nhất có thể là ảnh người mẫu mặc (không dùng được làm input thử đồ).
    Hợp cho: database web + bộ đánh giá tìm kiếm tiếng Việt (KHÔNG train SigLIP2 trên nó nếu dùng làm test).
    Bước tiếp: người dùng xin quyền + tạo HF token → tải parquet + mẫu ảnh → đếm loại (nhất là váy), tỉ lệ ảnh
    trải phẳng vs người mẫu mặc, độ phân giải.
13. **(2026-10-05) Khảo sát nguồn dataset trên mạng (CHƯA tải, chờ người dùng chọn).** Đã kiểm qua HF API/README:
    - **`weixiny0408/vtonqa` (HF, CC BY 4.0, không gated)** — ứng viên số 1 cho bộ test thực tế áo/quần/váy:
      279 ảnh người toàn thân 1280×1706 (nhiều người Đông Á, cả nam, nền không phải studio, có watermark
      Xiaohongshu → bản quyền ảnh gốc không rõ), 80 ảnh đồ 768×1024, 750 cặp unpaired (356 upper / 320 lower /
      74 whole), đã có agnostic/parse/densepose/openpose kiểu VITON-HD; kèm kết quả 10 model + điểm chấm của người.
      Unpaired → không có ground truth (chỉ FID/KID/chấm mù).
    - **DressCode** (cần cho fine-tune quần/váy): form + bản cam kết ký TAY, KHÔNG nhận email gmail (phải email
      trường), duyệt hằng tuần, không cấp cho công ty.
    - **`qa994/canifa-captions` (HF, không khai license)**: 1.883 sản phẩm Canifa, tên/mô tả tiếng Việt + caption
      Qwen2-VL, 3 URL ảnh/sp (Váy 133, Quần dài 156, Shorts 184; ~825 sp trẻ em). Hợp cho test retrieval tiếng Việt.
    - Phụ: `ArtmeScienceLab/Garments2Look` (Apache-2.0, auto-gated, ~50% ảnh sinh bằng AI, dạng cả bộ nhiều món);
      StreetTryOn (ảnh đường phố từ DeepFashion2, phải xin mật khẩu DF2); Kaggle Tiki fashion = chỉ có chữ, không ảnh.
    - **Yêu cầu dataset THẬT của người dùng** (theo `NguyenXuanHai-2026/10/NguyenXuanHai-2026⁄10⁄04.pdf` = Nhật ký
      nghiên cứu Tuần 1 đã nộp, mục 5.1 + 6): đồ Việt Nam phổ thông tầm trung (áo/quần/váy); người Việt cả nam và nữ;
      ảnh đời thường (điện thoại, nền/ánh sáng đa dạng, mờ/tối/chói, tư thế tự do); ảnh người dùng để **fine-tune**
      (không chỉ đánh giá); dữ liệu công khai, được phép dùng; mask/DensePose tự tạo bằng công cụ. Claude lúc đầu
      hiểu sai thành "chỉ bộ test". Lưu ý: fine-tune IDM-VTON cần **cặp** (ảnh món đồ + ảnh người mặc chính món đó).
    - Kiểm tra mẫu `canifa-captions`: ảnh 1517×2000, mỗi sp 3 ảnh trộn lẫn ảnh trải phẳng và ảnh người mẫu Việt mặc
      chính món đó (VD váy: 1 ảnh mặc + 2 ảnh trải phẳng) → có thể ghép cặp kiểu DressCode, nhưng là ảnh studio nền
      xám, không phải ảnh điện thoại; bản quyền thuộc Canifa.
    - Lỗi trong Nhật ký Tuần 1 (PDF) cần sửa ở báo cáo sau: bảng 5.2 ghi IDM-VTON "Chỉ học áo, quần" — đúng là chỉ học áo.
14. **(2026-10-05) NGƯỜI DÙNG CHỐT: fine-tune cho cả áo và quần; tự crawl dữ liệu từ web shop VN** (web phi thương mại,
    dùng cho đồ án). Khảo sát nhanh: không shop nào có `/products.json` công khai; robots.txt cho phép trang sản phẩm;
    sitemap sản phẩm: yody.vn (`sitemap_products_1.xml`, 2.853 sp, chỉ 1 ảnh/sp trong sitemap), coolmate.me
    (`sitemap/product0.xml`…), canifa.com (`sitemap_products.xml`), ivymoda.com, elise.vn. Album ảnh nạp bằng JS →
    cần parser riêng từng site. Đề xuất (chờ chốt): crawl thử ~200 sp → tự phân loại ảnh trải phẳng / người mặc →
    đếm số cặp dùng được theo loại đồ trước khi crawl toàn bộ.
15. **(2026-10-05) Người dùng chốt fine-tune 3 loại: áo, quần, váy/đầm (đồ che toàn thân). Gom dữ liệu nhiều nguồn, mỗi
    nguồn lấy một phần.** Khảo sát (đã kiểm qua HF API/README, CHƯA tải):
    - `glanceai/VTON-Synthetic-Pairs` — CC BY 4.0, mở; áo + quần (KHÔNG có váy), train 45.365 cặp (quần 21.648), đúng
      định dạng IDM-VTON (cloth/image/agnostic-mask/image-densepose/*_tagged.json), 768×1024; ảnh SINH bằng Flux, người
      mẫu kiểu phương Tây, nền xám studio; có cặp lệch đồ (VD quần đi kèm áo cùng chất liệu). Parquet ~0,48 GB/shard.
    - DressCode (áo/quần/đầm 53.795 cặp): chính thức cần form + email trường. Bản sao không chính thức trên HF:
      `JianhaoZeng/Dresscode` (74 GB, zip chia 2 phần), `zhengchong/DressCode-Test` (1,3 GB, chỉ tập test),
      `jiwoohong93/dresscode_agnostic_and_densepose` (10 GB). Giấy phép gốc: phi thương mại, học thuật.
    - `IMAGDressing/IGPair` — 324.857 cặp, 86.873 món, 18 loại, >2K, ảnh từ internet, nhiều bối cảnh; gated (form, email
      trường, phi thương mại); 149 GB zip chia 35 phần (khó tải một phần).
    - `alibaba-yuanjing-aigclab/ViViD` — 9.700 cặp đồ–video áo/quần/đầm, 832×624 (thấp hơn 1024×768), Net-A-Porter;
      Apache-2.0 (repo), mở; 1 file zip 32 GB.
    - Chỉ để đánh giá: `TaobaoTmall-AlgorithmProducts/Tstars-VTON` (1.780 mẫu, 799 mẫu 1 món; up/coat/pant/skirt/dress;
      ảnh đời thường có nhãn ánh sáng/nền/độ nét; CC BY-NC-ND; 5×1,46 GB parquet), VTONQA (mục 13).
    - Loại: LAION-Garment (ảnh đồ do model try-off sinh), Garments2Look (cả bộ), MV-Fashion (754 món, gated),
      Indian-Style (đồ Ấn), Mobiusi (mẫu nhỏ), các bản DressCode trên Kaggle (không mô tả).
    - Lưu ý khi trộn nguồn: tạo lại mask/DensePose bằng MỘT pipeline chung cho mọi nguồn; giữ 1024×768.
16. **(2026-10-06) Người dùng: KHÔNG chờ duyệt email (DressCode/IGPair) → chỉ dùng nguồn mở + bản sao.** Script mới ở
    `scripts/data/` (chạy ở máy local, dữ liệu nằm ở thư mục gốc repo):
    - `remote_zip.py` + `get_zip_subset.py`: đọc zip trên HF bằng HTTP Range, chỉ tải thư mục cần (không tải cả 74 GB).
      DressCode (bản sao JianhaoZeng): images + label_maps + keypoints 3 loại (~11,8 GB) → `DressCode/`; bỏ dense/
      skeletons (~61 GB). Train: áo 13.563 / quần 7.151 / đầm 27.678 cặp; test paired 1.800/loại.
      ViViD: images + videos của quần & đầm (~3,6 GB) → `ViViD/` (người mặc là video mp4 832×624, CHƯA trích khung).
    - `get_glance.py` → `Glance/<subset>/<split>/` đúng bố cục VITON-HD (+ *_tagged.json). Mặc định: quần 3 shard
      train/subset, áo 1 shard/subset, test 1 shard/subset (venv `.venv` có pyarrow).
    - `get_eval_sets.py` → `eval_sets/VTONQA/` + `eval_sets/Tstars/<up|pant|skirt|dress>/` (1 shard, mẫu một món).
    - `get_canifa.py` → `VN_shops/canifa/<upper|lower|dress>/` (962 sp người lớn, 2.886 ảnh; váy ít: ~14 váy liền,
      ~45 chân váy). CHƯA tách ảnh trải phẳng / ảnh người mặc.
    - Việc tiếp: kiểm tra dữ liệu đã tải; trích khung ViViD; tách cặp Canifa; viết crawler Yody/IVY/Elise (nhiều váy);
      pipeline mask/DensePose chung cho mọi nguồn.
17. **(2026-10-06) Người dùng: "lấy dataset đúng càng nhiều càng tốt". Kết quả tải (đã kiểm: đủ file, ảnh mở được):**
    - DressCode (bản sao): áo 15.363 / quần 8.951 / đầm 29.478 cặp, 0 thiếu (13 GB, `DressCode/`).
    - Glance: tải ĐỦ — train 45.365 / test 7.683 (`Glance/`, ~22 GB gồm cả `_parquet`).
    - ViViD: áo 4.823 / quần 2.133 / đầm 2.744 cặp đồ–video (7,2 GB, `ViViD/`), chưa trích khung.
    - **DeepFashion2** (bản sao `sahirp/deepfashion2`, không mật khẩu): `get_deepfashion2.py`. Ảnh món đồ = item
      viewpoint 1 (không người mặc, phần lớn do NGƯỜI MUA tự chụp); ảnh người = cùng pair_id/style/category, chính diện,
      occlusion ≤ 2, không zoom, scale ≥ 2 (không lấy ảnh nghiêng/quay lưng). 39.600 cặp (train 33.534 / val 6.066;
      áo 17.810, quần+chân váy 11.933, đầm 9.857), 46.911 ảnh, 3,5 GB. Kiểm mắt: ghép đúng món, người châu Á, ảnh đời
      thường. Hạn chế: chiều cao trung vị 624 px (8% ≥ 1024) → nên là phần nhỏ hoặc train 512×384; một số ảnh món đồ
      thiếu (quần chụp 1 ống) → cần lọc.
    - Tstars: tải đủ 5 shard (~120 mẫu một món/shard); `meta_s<shard>.jsonl`.
    - `crawl_canifa.py`: crawl canifa.com (sitemap, 932 sp người lớn: 643 áo / 280 quần / 9 váy liền), ảnh gom theo màu
      → `VN_shops/canifa_site/`. IVY moda: 3.407 URL sp (1.059 đầm/váy), người mẫu Việt nhiều bối cảnh nhưng KHÔNG có ảnh
      trải phẳng → không thành cặp, chưa crawl. Elise/Yody: ảnh nạp bằng JS, chưa crawl.
    - Kết quả cuối: Tstars 600 mẫu một món (5 shard); crawl Canifa 895 sp → 4.703 ảnh (áo 3.243 / quần 1.402 / váy 58).
    - **Đề xuất tiếp (người dùng đã đồng ý, xem mục 18):** chạy so sánh 3 model (IDM-VTON / CatVTON-mix / FastFit) trên DressCode test
      (~200 cặp/loại, SSIM/LPIPS/FID) + Tstars/VTONQA (chấm mù) TRƯỚC khi xử lý dữ liệu train — cổng quyết định mục 5.3
      báo cáo Tuần 1, ~3–5 USD.

18. **(2026-10-06) ĐÃ VIẾT XONG (chưa chạy GPU) thí nghiệm so sánh 3 model — cổng quyết định chọn model cho quần/váy.**
    - Dữ liệu (`scripts/data/make_compare_sets.py` → `compare_data/`, toàn symlink, ~1,1 GB khi chép thật):
      (A) DressCode test PAIRED 150 cặp/loại (rải đều trên tập test), cùng danh sách cho 3 model, mỗi model đọc đúng
      định dạng chính thức: IDM-VTON cần image-densepose + dc_caption.txt (đã tải gói `DressCode_add.tar.gz` 1,9 GB
      của tác giả IDM từ SharePoint KAIST, giải nén vào `DressCode/<loại>/`) + skeletons (đã tải); CatVTON/FastFit dùng
      mask + dwpose của `zhengchong/DressCode-Test` (tải về `eval_sets/DressCode-Test/`). (B) ảnh đời thường 438 mẫu:
      Tstars 100/loại (bỏ ảnh trẻ em; quần ít nên lấy hết 22 quần + chân váy) + VTONQA 50/50/38 (bỏ ảnh quá dọc
      tỉ lệ < 0,7 — demo cắt giữa 3:4 sẽ mất tới 44% chiều cao — và ảnh cạnh ngắn < 512 px).
      Đã kiểm (2026-10-06): mọi file DC đọc được, đúng 768×1024, đủ caption/keypoint 18 điểm, mask hợp lý; ảnh wild
      đọc được, đều ảnh dọc.
    - Script máy Vast: `setup_compare.sh` (ckpt tiền xử lý IDM thay con trỏ LFS, thư viện AutoMasker cho CatVTON, venv
      FastFit + FastFit-SR-1024 + Human-Toolkit, kiểm tra import), `run_compare.sh` (SMOKE=1 chạy thử; A: inference_dc.py
      gốc / catvton_infer.py ckpt mix 1024 / infer_datasets.py gốc → compute_metrics.py SSIM/LPIPS theo loại;
      B: `wild_idm.py`, `wild_catvton.py`, `wild_fastfit.py` = pipeline demo của từng tác giả, lưu ảnh + mask + log
      giây/ảnh + lỗi tiền xử lý). Local: `push_compare.sh <PORT> <IP>`. Thông số = mặc định tác giả (IDM 30 bước/2.0;
      CatVTON 50/2.5; FastFit 50/2.5), cả 3 ở 1024×768.
    - **Bản nhanh (người dùng cần kết quả gấp, 2026-10-06):** giảm còn DC 100 cặp/loại (300) + wild 150 (Tstars 35 +
      VTONQA 15 mỗi loại); `setup_all.sh` cài IDM + CatVTON song song rồi setup_compare; `run_compare.sh` chạy 3 model
      SONG SONG trên 1 GPU (PARALLEL=1 mặc định, cần ≥ 48 GB; PARALLEL=0 chạy lần lượt), một model lỗi không dừng
      model khác. Ước tính H100: cài ~25 phút + thử ~10 phút + chạy ~45–60 phút ≈ 1,5 h ≈ 3–4 USD.
      `setup_catvton.sh` sửa: không còn lỗi khi máy không có VITON-HD.
    - Chưa làm: trang chấm mù cho phần B (làm khi có kết quả); FID/KID phần A tính ở local bằng `compute_fid.py`.

19. **(2026-10-06, đêm) ĐÃ CHẠY so sánh 3 model** trên máy Vast H100 cũ (instance 53964775, `ssh -p 17551
    root@ssh9.vast.ai`), ~2,5 h ≈ 5,5 USD. Đã tải hết về `results/compare/` (kiểm: 300 ảnh DC + 150 ảnh wild + 150 mask
    mỗi model, 0 ảnh hỏng) rồi **Stop máy** (người dùng đồng ý; CHƯA Destroy — người dùng tự Destroy).
    - Sự cố đã sửa: venv IDM thiếu `av`; `infer_datasets.py` của FastFit lỗi với tensor (pipeline gọi `.size[1]`) →
      `scripts/vast/dc_fastfit.py` (cùng dữ liệu/mask/dwpose chính thức, đưa ảnh PIL như demo). Cảnh báo libcusparse của
      bitsandbytes trong venv IDM vô hại.
    - **A. DressCode paired (100 cặp/loại, 1024×768, mỗi model tiền xử lý chính thức của tác giả)** — SSIM↑ / LPIPS↓:
      | Model | Áo | Quần/chân váy | Đầm | FID↓ (300 ảnh) |
      |---|---|---|---|---|
      | IDM-VTON | 0,9313 / **0,0488** | 0,9113 / **0,0589** | **0,8806 / 0,0901** | **21,82** |
      | CatVTON-mix | 0,9215 / 0,0640 | 0,8977 / 0,0832 | 0,8597 / 0,1272 | 26,94 |
      | FastFit-SR | **0,9326** / 0,0623 | **0,9203** / 0,0713 | 0,8578 / 0,1283 | 23,67 |
      KID âm ở n=100 (ước lượng không chệch, mẫu nhỏ) → KHÔNG dùng; FID với n ≤ 300 chỉ để so tương đối.
      Bất ngờ: IDM-VTON (chưa học quần/váy) tốt nhất LPIPS cả 3 loại — trái với bảng FastFit paper (khác protocol:
      họ unpaired, đủ tập). Kiểm mắt: CatVTON có lúc sửa lan ngoài món đồ (đổi áo khi thử chân váy; đầm sơ mi → áo +
      chân váy). Thời gian wild (24/18/19 s/ảnh) đo khi 3 model chạy SONG SONG → không phải tốc độ thật.
    - **B. Ảnh đời thường 150 mẫu:** cả 3 model 150/150, 0 lỗi tiền xử lý. Trang chấm mù đã dựng:
      `results/compare/blind/index.html` (khoá `key.json`; chấm xong xuất CSV →
      `python3 scripts/data/make_blind_sheet.py --score ratings.csv --out results/compare/blind`).
    - **Chờ:** người dùng chấm mù phần B → chọn model (cổng quyết định). Chưa kết luận chọn model chỉ từ phần A.
    - **Báo cáo ngắn đã viết: `BAO_CAO_SO_SANH_3_MODEL.md`** (quá trình, kết quả, giải thích, quy tắc chọn model).
      Tỉ lệ ảnh IDM có LPIPS thấp hơn: vs CatVTON 96–98%, vs FastFit 77–93% tuỳ loại. Hình: `results/compare/figs/`.

20. **(2026-10-11) Khảo sát lại model thử đồ (2025–2026) — `KHAO_SAT_MODEL_VTON_2026-10.md`.** CHƯA chạy gì, chờ chốt.
    - Phát hiện chính: bảng Tstars-Tryon 1.0 (arXiv 2604.19748) chấm trên CHÍNH bộ Tstars-VTON (phần B của mình) bằng VLM:
      model sửa ảnh mở (FireRed-Image-Edit-1.1 8,86; FLUX.2-klein-9B 8,80; FLUX.2-dev 8,76; Qwen-Image-Edit-2511 8,12)
      vượt xa try-on chuyên dụng (CatVTON 6,66; FastFit 6,45; Leffa 6,05; FitDiT 5,15). IDM-VTON không có trong bảng.
      Ngược lại trên DressCode paired (PROMO, 2603.11675) Qwen-Image-Edit-2509 zero-shot kém (LPIPS 0,183) → chỉ số quyết định.
    - Try-on chuyên dụng mới có trọng số: JCo-MVTON (FLUX.1-dev, không mask, 3 ckpt áo/quần/đầm), RefTon (Kontext LoRA,
      1024×768), Layering VTON (Qwen-Image-Edit LoRA, 512×896, số DressCode rất cao), FASHN v1.5 (972M, Apache, không
      mask, chỉ 576×864). Loại: OrthoTryOn (chỉ áo, 512), OmniVTON++ (512), DeCo-VTON (cải tiến nhỏ họ CatVTON).
      Không có trọng số: Tstars-Tryon, Oxygen-TryOn, WearWow, Voost, PROMO.
    - Đề xuất (chờ chốt): thêm FireRed-Image-Edit-1.1 + FLUX.2-klein-4B + JCo-MVTON vào cùng thí nghiệm mục 19 (cùng 150
      ảnh wild + 300 DC, cùng trang chấm mù) ~4–6 USD, rồi chấm mù một lần. Đổi model nền → LoRA IDM-VTON (mục 9) phải
      làm lại cho model mới.
    - **Người dùng thêm tiêu chí (2026-10-11): nhanh nhất có thể + chính xác cao + bài báo uy tín.** Bổ sung mục 4b file khảo
      sát. Tốc độ cùng điều kiện (FastFit paper, H100, 20 bước): FastFit 1,16 s, CatVTON 2,10, IDM-VTON 2,76, Leffa 3,32,
      Any2AnyTryon 12,19 → IDM chỉ chậm hơn ~1,6 s mà chính xác hơn → không đổi sang FastFit vì tốc độ. Tăng tốc rẻ: IDM 30→20
      bước + tiền xử lý một lần lúc upload ảnh. Bộ thử đề xuất mới (chờ chốt): IDM-VTON 20 bước, FLUX.2-klein-4B (4 bước,
      ~1,2 s/5090, Apache, chưa có bài hội nghị), DeCo-VTON 1024 (ECCV 2026). Chưa biết GPU chạy web thật → cần để đặt mục tiêu giây.
    - **Kiểm kỹ (2026-10-11, mục 4c file khảo sát):** Mobile-VTON (CVPR 2026) → LOẠI: chỉ train áo, không có số GPU, yếu
      chữ/logo, cần mô tả chữ từng món, script chính thức sót `if i >= 4: break`. Đọc toàn văn paper (2026-10-11): mục tiêu là điện thoại
      (~80 s/ảnh, không phải tốc độ), train từ đầu + chưng cất SD3.5-L, repo không có code train; ảnh đời thường không hơn IDM
      (CLIP-I 0,902 vs 0,931, FID 12,10 vs 11,37); bảng ablation DressCode chép nhầm số VITON-HD → vẫn LOẠI.
    - **Đo thật trên GPU local RTX 4060 Laptop 8 GB (2026-10-11, mục 4d file khảo sát; `scripts/bench/`, `results/bench_local/`;
      môi trường + trọng số nằm ở `~/vton_bench/` ngoài repo):** 1024×768 bf16 CFG 2,5, cùng mẫu: Mobile-VTON 28 bước 21,2 s
      (0,76 s/bước, 5,3 GB), CatVTON-mix 1,03–1,07 s/bước (50 bước 51,7 s, 3,8 GB). Ước Mobile nhanh hơn IDM ~1,8×/bước (qua tỉ
      lệ IDM/CatVTON của bảng FastFit) → ~2,4 s vs 4,46 s trên H100, ngang FastFit. "0,41B" chỉ là TryonNet; tổng nạp 1,78B.
    - **Model dùng mask có sinh lại cả ảnh không** (đo 900 ảnh DC mục 19, vùng ngoài mask nới 15 px): IDM/CatVTON có — lệch
      0,7–2,2/255, PSNR 35–42 dB, mất vân mịn (hình `results/compare/figs/lech_ngoai_mask.jpg`); FastFit dán lại ảnh gốc
      (lệch 0,03–0,09, PSNR 60–67 dB). Đề xuất: thêm bước dán lại (repaint) cho IDM-VTON trên web.
 DeCo-VTON (ECCV 2026) → NÊN THỬ: kiến trúc
      = CatVTON (SD1.5, 860M), 1 ckpt DressCode-1024 cho áo/quần/đầm, 512: 1,3 s / 2,26 GB (H200); số DressCode 1024 của họ:
      FID 2,22 (IDM 3,80) nhưng LPIPS/SSIM IDM vẫn tốt hơn. Tích hợp rẻ: dùng lại `compare_data/dc/catvton/` + mask wild
      của CatVTON trong `results/compare/wild/catvton/masks/`.

21. **(2026-10-12) Nguồn crawl cho định vị luxury thanh lịch VN + châu Á (CHƯA crawl).** Xu hướng 2026 (Bazaar VN, AEON, Who What
    Wear, Tatler Asia, RUSSH): quiet luxury — màu trung tính (be, kem, xám, đen), may đo (suit/tuxedo mùa hè, quần ống rộng), đầm
    midi, áo blouse; Hàn/Nhật: Low Classic, Recto, Andersson Bell, Auralee, Comoli; Đông Nam Á: Love, Bonito (SG), Kloset (TH);
    VN: IVY moda (không có ảnh trải phẳng), Elise, NEM, Hnoss, Lamer, Sixdo, Rechic, Marc. Thử `/products.json` (Shopify): chỉ
    ssstein.com trả về; các trang còn lại nạp bằng JS → cần trình duyệt tự động (Playwright). Đề xuất: thăm dò 5–6 trang/nền tảng
    (Musinsa, W Concept, Love Bonito, Zalora, Elise, NEM) xem có ảnh trải phẳng + người mẫu châu Á + độ phân giải, chọn 2–3 trang.
    **Thăm dò (2026-10-12, `scripts/data/probe_sites.py`, ảnh `results/crawl_probe/`):** **Musinsa** (HQ): ảnh trải phẳng/ghost
    + người mẫu Hàn, 1200×1440, cả nam & nữ → ghép cặp được. **Aristino** (VN, nam cao cấp): người mẫu Việt trước/nghiêng/sau +
    ảnh trải phẳng 1500×1500 → ghép cặp được (chỉ nam). **Elise, IVY moda** (VN, nữ cao cấp): CHỈ ảnh người mẫu Việt (1500×2250 /
    1400×2100), không có ảnh trải phẳng → không ghép cặp; dùng làm ảnh người để đánh giá/hiển thị. Uniqlo, Zara: chặn bot ("Access
    Denied"); Love Bonito, W Concept, Urban Revivo, Massimo Dutti, Routine: chưa lấy được link sản phẩm (nạp JS); NEM: lỗi chứng chỉ.
    **DressCode**: lấy mẫu 40 ảnh → ~15% nam, người mẫu phương Tây, ảnh cắt ngang mặt → THIẾU dữ liệu nam + người châu Á.
    Thiếu: nguồn NỮ cao cấp VN/châu Á có ảnh trải phẳng (thử tiếp Hnoss, Lamer, Sixdo, Marc, Dottie, Chic-land, W Concept, 29CM).

22. **(2026-10-12) ĐANG CRAWL (người dùng đồng ý).** Script: `scripts/data/crawl_musinsa.py` (API danh sách + trang sản phẩm, ảnh
    rộng 1024 px, tối đa 6 ảnh/sp) → `Asia_shops/musinsa/` (10.669 sp: nam áo/quần + nữ áo/quần/đầm-chân váy, mỗi nhóm ~2.500 sp
    bán chạy); `scripts/data/crawl_haravan.py` (`/collections/all/products.json` của Haravan/Shopify, có mô tả tiếng Việt + size/giá)
    → `VN_shops/haravan/<domain>/`: aristino 1.917, torano 201, biluxury 332, nemshop 1.265 sp (xong); marc, chicland, dottie đang chạy.
    Ghép cặp: `scripts/data/classify_worn_flat.py` — Keypoint R-CNN: "người mặc" phải có đầu (hoặc cổ chân với quần), đủ khớp theo
    loại đồ, quay mặt trước; còn lại tách nền → trải phẳng / cận chi tiết / nhiều món; ghép ảnh trải phẳng có màu gần nhất
    (≤ 30). Bản đầu (Faster R-CNN chỉ phát hiện người) nhầm áo ghost thành người mặc → đã sửa. Thử 40 sp Musinsa nam áo: 16 sp có
    cặp, 30 cặp, kiểm mắt đúng. Ước Musinsa ~35–40% sp ghép được → khoảng 7–8 nghìn cặp.
    Trang chấm mù v2 (ảnh đời thường, "dùng được/không", 4 ứng viên): `results/blind_v2/index.html` (`scripts/data/make_blind_v2.py`).

23. **(2026-10-14) KẾT QUẢ CHẤM MÙ v2 + ghép cặp xong.** Người dùng chấm 3 lượt (150 mẫu đời thường, 500 ảnh), file ở
    `results/blind_v2/ratings/` (`user_ratings.csv`, `chamu_Codex.csv`, `chamu_Codex_blind.csv`). Tỉ lệ "dùng được" theo đa số 3 lượt:
    | Model (cấu hình) | Tất cả | Áo | Quần/chân váy | Đầm |
    |---|---|---|---|---|
    | **DeCo-VTON 512×384, 10 bước (2,4 s)** | **72%** | **86%** | **62%** | **68%** |
    | FastFit 1024×768, 10 bước (10 s) | 43% | 64% | 24% | 42% |
    | CatVTON 512×384, 10 bước (2,0 s) | 19% | 24% | 22% | 12% |
    | Mobile-VTON 1024×768, 8 bước (6 s) | 12% | 12% | – | – |
    Thứ hạng giống nhau ở cả 3 lượt; khớp giữa các lượt 72–76%. DeCo tốt nhất/đồng hạng ở 106/150 mẫu; 26 mẫu không model nào dùng
    được (13 quần, 10 đầm). Lỗi chính (ảnh `results/blind_v2/loi_*.jpg`): Mobile giữ dáng/có khi giữ nguyên áo cũ (không có mask);
    DeCo quần/đầm hỏng khi **đổi dáng** (váy↔quần, ngắn↔dài, đầm khác độ dài) vì mask theo đồ đang mặc, và tư thế ngồi/xổm.
    → **Đề xuất chốt DeCo-VTON 512×384, 10 bước cho cả 3 loại** (chờ người dùng xác nhận). Áo đạt mức ≥ 80%; quần/đầm chưa đạt → cải
    thiện bằng mask theo dáng đồ mới (dài/ngắn, váy/quần) rồi fine-tune. Loại Mobile-VTON, CatVTON; FastFit chậm hơn mà kém hơn.
    **Ghép cặp (classify-all xong):** 5.184 cặp — nam áo 2.533, nam quần 1.093, nữ áo 393, nữ quần/chân váy 528, nữ đầm(+chân váy
    Musinsa) 510, khác 127; Musinsa 3.057 (29% sp), Aristino 1.790, Biluxury 189, Torano 78, NEM 36, Dottie 16, Marc 15, Chicland 3.
    Kiểm mắt 16 cặp ngẫu nhiên (`results/crawl_pairs_sample.jpg`): ~4 lỗi (ảnh "đồ" thực ra là người mặc bị cắt đầu, ảnh cận chi
    tiết, ảnh 2 người) → cần lọc lần 2. Thiếu nhiều: nữ áo, nữ đầm.

24. **(2026-10-15) NGƯỜI DÙNG CHỐT: mô hình thử đồ = DeCo-VTON 512×384, 10 bước, cho cả áo/quần/đầm** (kết quả chấm mù mục 23).
    Loại hẳn Mobile-VTON, CatVTON, FastFit; IDM-VTON không còn là model nền (không chạy nổi 8 GB). Mục 2 ("mô hình nền đang
    được chọn qua thí nghiệm") coi như đã có kết luận. Việc tiếp theo: (1) lọc lần 2 bộ 5.184 cặp đã ghép (loại ảnh "đồ" là
    người bị cắt đầu, ảnh cận chi tiết, ảnh 2 người); (2) mask theo dáng đồ MỚI (dài/ngắn, váy↔quần) để sửa lỗi quần/đầm;
    (3) rồi mới fine-tune DeCo-VTON. Lưu ý: LoRA IDM-VTON (mục 9) bỏ, phải làm lại cho DeCo-VTON (kiến trúc họ CatVTON, SD1.5).

    **Lọc lần 2 XONG (2026-10-15)** — `scripts/data/filter_pairs.py` (Keypoint R-CNN chạy lại trên mọi ảnh, cache `det_cache.json`
    mỗi nguồn; ghi `pairs_clean.jsonl` + `pairs_rejected.jsonl` có lý do): **5.184 → 4.609 cặp sạch** (loại cloth_has_person 241,
    cloth_cropped 194, person_multi 110, person_small 21, cloth_small 9). Bản đầu dùng luật lỏng loại tới 1.994 cặp nhưng kiểm mắt
    thấy 13/18 là loại nhầm (áo trải phẳng bị nhận là người) → chỉnh ngưỡng (đầu, hoặc điểm ≥ 0,97 và ≥ 9 khớp). Phân bố cặp sạch:
    nam áo 842 + (nhãn tiếng Việt Aristino: polo/sơ mi/…), nam quần 759, nữ quần/chân váy 453, nữ áo 368, nữ đầm/chân váy 313.
    **Còn lỗi (kiểm mắt 18 cặp giữ lại: ~4 lỗi ≈ 20%, mẫu nhỏ):** ảnh "đồ" gồm 2 món (2 quần/2 áo cạnh nhau), ảnh cận vải (camo
    hồng) lọt qua, 1 "ảnh người" thực ra là áo trải phẳng. Chưa có luật tự động cho các lỗi này — cần thêm nếu muốn sạch hơn.

    **Lọc lần 3 XONG (2026-10-15)** — SigLIP v1 base zero-shot (`classify_siglip.py` → `siglip_cache.json`; `apply_siglip_filter.py`),
    bắt đúng 3 lỗi còn lại ở trên: ảnh đồ nhiều món (P ≥ 0,9), ảnh cận vải (P ≥ 0,1), "ảnh người" không phải người (P < 0,36).
    Ngưỡng chọn theo kiểm mắt top-40 mỗi loại. **4.609 → 4.386 cặp** (loại person_notperson 100, cloth_multi 72, cloth_detail 51).
    Kiểm mắt lại: 24 cặp giữ lại không thấy lỗi rõ (1 ảnh áo cắt ngang cằm, cận biên); 18 cặp bị loại đều loại đúng → lỗi còn lại
    ước vài %. **File tổng: `pairs_final_all.jsonl`** (4.386 dòng; thêm `source`, `norm_cat` = upper/lower/dress/other). Theo từng
    nguồn: `<root>/pairs_final.jsonl`. Phân bố `norm_cat`: upper 2.582 (nam 762 + Aristino không rõ giới 1.470 — đều là đồ nam — + nữ
    350), lower 1.425 (nam 730, nữ 440, không rõ 255), dress 315 (nữ 308), other 64 (bộ đồ nhiều món, dây lưng → NÊN BỎ khi train).
    Nguồn: Musinsa 2.590, Aristino 1.614, Biluxury 116, Torano 49, còn lại 17. Nghiêng mạnh về **nam**; nữ chỉ ~1.100 cặp
    (áo 350 / quần 440 / đầm 308) — còn thiếu dữ liệu nữ, nhất là đầm. Đặt venv: đã `uv pip install sentencepiece protobuf` vào
    `~/vton_bench/.venv_cat`.

    **Trộn DressCode?** (2026-10-15, đã xem ảnh) Chỉ nên dùng làm phần "ôn lại" nhỏ (~20–30% mỗi batch, bỏ ảnh nam/cắt mặt), KHÔNG
    làm nguồn miền chính: DressCode là người mẫu phương Tây, đầm cocktail/dự tiệc kiểu YOOX, lệch định vị luxury thanh lịch VN +
    châu Á; DeCo-VTON đã train sẵn trên DressCode nên trộn thêm hầu như không dạy gì mới. Chỗ thiếu thật là ảnh nữ châu Á.
    **Thăm dò shop nữ (2026-10-16):** loại Rubies, MM Outfit, Cocosin (chỉ ảnh người mẫu, 0 cặp), Emmiol (người mẫu phương Tây trông
    như ảnh AI, "ảnh đồ" là ảnh người cắt), ZIGZAG/A-BLY/Pomelo/Zalora VN (lẫn mỹ phẩm, không lấy được ảnh/link), Hnoss/Lamer/Sixdo/
    Gumac/Eva de Eva (không vào được). **CHỌN 29CM** (29cm.co.kr): người mẫu Hàn, phong cách quiet luxury, ảnh trải phẳng +
    người mẫu 1500×2000, API công khai (`display-bff-api` liệt kê, `bff-api.29cm.co.kr/api/v5/product-detail/<id>` lấy ảnh).
    `scripts/data/crawl_29cm.py` (ảnh thu nhỏ cạnh dài 1280, 6 ảnh/sp, ≤ 500 sp/nhóm nhỏ, 32 nhóm áo/knit/quần/chân váy/đầm) →
    `Asia_shops/29cm/`: **14.393 sp** (áo 7.396 / quần 3.933 / đầm-chân váy 3.064), 56.642 ảnh, 7,4 GB. Ghép cặp + 2 lớp lọc:
    2.479 → 1.977 → **1.919 cặp nữ sạch** (1.279 sản phẩm, 293 thương hiệu, thương hiệu lớn nhất 6,4%). Kiểm mắt 24 cặp: 0 lỗi rõ.
    Lưu ý khi crawl: chạy 2 tiến trình song song làm `items/meta.jsonl` bị trùng — đã loại trùng; thư mục tạm của phiên (tmpfs)
    bị dọn qua ngày → script/ảnh thử trong scratchpad mất, repo không ảnh hưởng.
    **File tổng `pairs_final_all.jsonl` (`scripts/data/merge_pairs.py`): 6.305 cặp** — upper: nam 762 + Aristino 1.470 (đồ nam) + nữ
    1.385; lower: nam 730 + nữ 1.009 + không rõ 255; dress: nữ 623 (+7); other 64 (bỏ khi train). Nữ ≈ 3.000 cặp (trước 1.100).
    Nguồn: Musinsa 2.590, 29CM 1.919, Aristino 1.614, Biluxury 116, Torano 49, còn lại 17. Còn nghiêng nam ở áo/quần; đầm 623 là ít nhất.

25. **(2026-10-18) Định vị web = luxury châu Á cho CẢ NAM VÀ NỮ (người dùng đính chính; Claude từng hiểu nhầm thành thiên nữ).**
    Mục tiêu bộ train fine-tune DeCo-VTON: ~6.000 cặp, nam:nữ ≈ 1:1 (~3.000/~3.000; đầm/váy chỉ nữ ~700), cân theo loại đồ;
    giới hạn Aristino ≤ ~1/3 phần nam (ảnh na ná nhau), bù bằng Musinsa nam; bỏ `other`; phần cắt bớt để riêng, không xoá.
    Trộn DressCode ~20–30% mỗi batch (không tính vào 6.000). Đang crawl tiếp 29CM với `--per 1500` (mọi nhóm trước đó chạm trần
    500) để bù nữ, nhất là đầm; xong thì chạy lại classify_worn_flat → filter_pairs → SigLIP → merge_pairs. Ablation 25% vs 100% dữ liệu khi train.
    **Chốt (2026-10-18): KHÔNG đưa đồ truyền thống** (áo dài, kimono, hanbok, thobe/abaya…) vào phạm vi — catalog web do nhóm tự chọn,
    chỉ áo/quần/đầm luxury hiện đại. Ghi vào "Hạn chế / hướng phát triển" khi viết báo cáo (đồ dài nhiều lớp, tay rộng, không có trong DressCode).

26. **(2026-10-18) Service thử đồ + chuẩn bị fine-tune DeCo-VTON.** (Lịch: hôm nay là cuối TUẦN 3 của kế hoạch 9 tuần 28/09–29/11.)
    - **Service xong, đã test đầu-cuối:** `services/tryon/tryon.py` (DeCo-VTON ckpt `DressCode-512`, 512×384, 10 bước, CFG 2,5 = cấu hình chấm
      mù v2) + `services/tryon/app.py` (FastAPI `POST /tryon`: person, cloth, category=upper|lower|dress, seed → JPEG cùng kích thước ảnh người;
      400 nếu category sai; `GET /health`). Chạy: `cd services/tryon && ~/vton_bench/.venv_cat/bin/uvicorn app:app --port 8001`. Môi trường
      `.venv_cat` (đã cài fastapi/uvicorn/python-multipart; detectron2/densepose vendored trong `catvton_src`, DeCo + AutoMasker từ `deco_src`).
      Có **dán lại ảnh gốc** ngoài mask (nới 2% + làm mềm), vùng sinh phóng về độ phân giải gốc → mặt/nền/tay giữ nguyên ảnh gốc.
      VRAM đỉnh 3,8 GB (alloc) / 4,7 GB (reserved). Biến `VTON_UNET=<thư mục ckpt>` để dùng ckpt fine-tune.
    - **Tốc độ đo hôm nay KHÔNG đại diện:** 6,7 s/ảnh (mask 0,5 s + sinh 6,2 s), vì GPU bị khoá 780 MHz / ~20 W (SW thermal + power cap) do CPU
      90–97°C — đang chạy game (Reverse 1999/Proton) + crawl. Lúc chấm mù đo 2,4 s/ảnh. Phải đo lại khi máy rảnh.
    - **Mask theo dáng đồ mới (`shape_mask.py`) → KHÔNG hiệu quả với model gốc, đã TẮT mặc định.** Thử 100 mẫu quần/đầm wild (nhãn kind/hem gán tay
      `results/tryon_shape_mask/labels_kind_hem.json`, kết quả `results/tryon_shape_mask/shape/`), Claude xem 48 mẫu đầu so với ảnh chấm mù:
      0 mẫu tốt hơn rõ, ~7 mẫu tệ hơn (vải lem ra chân, đổi màu áo), còn lại giống. Lý do: model gốc tô KÍN vùng mask bằng vải → mask to = đồ to.
      SigLIP v1 đoán dáng (garment_shape.py) cũng sai nhiều (quần ống rộng → chân váy). → Dùng shape_mask làm **tăng cường mask khi train**.
    - **Script fine-tune viết theo paper** (bản phát hành DeCo không có code train): `scripts/train/train_deco.py` — loss chỉ nửa người, nửa đồ thêm
      nhiễu cùng t, DREAM λ=10, CFG drop 10%, AdamW 1e-5, wd 1e-2, clip 1, bf16, init từ DressCode-512; thêm tăng cường mask theo dáng (aug_p 0,5).
      Chạy thử local (chỉ attention 49,6M, 20 bước, 3,5 s/bước, 4,9 GB) OK; ckpt nạp lại được vào service. Full UNet 860M cần GPU ≥ 40 GB → Vast
      (`scripts/vast/train_deco.sh`). Paper: DressCode 32K bước × batch 128 trên 2×H200 ~20 h; mình ~6k cặp → ~2.000 bước × 32 là đủ thử (~5 epoch).
    - Dữ liệu train: `scripts/train/prep_deco_data.py` (cùng tiền xử lý với service) → `train_data/deco512/` (đang chạy, ~2,5 mẫu/s).
    - **Kiểm chứng service = cấu hình đã chấm:** chạy service mặc định (mask gốc) trên 18 mẫu (gồm các mẫu shape_mask làm hỏng) → 17/18 gần như giống
      ảnh chấm mù (lệch trung bình 3,5–6,5/255 do khác bản AutoMasker + nén JPEG; 1 mẫu khác ở giày/tất). → Các mẫu hỏng đúng là do shape_mask.
    - **Cân bằng dữ liệu train:** `scripts/train/select_balanced.py` → `index_train.jsonl` (train đọc file này) + `index_cut.jsonl` (phần cắt, giữ lại).
      Giữ mọi nguồn trừ Aristino; Aristino ≤ 830 (= 1/3 phần nam). Kết quả dự kiến: nam ≈ 2.490 / nữ ≈ 3.030 (45:55 — nam khác Aristino chỉ có 1.657).
    - **DressCode replay (20–30%): BỎ ở lần train đầu** — DeCo đã train trên DressCode; lần đầu đo riêng tác dụng dữ liệu mới. Nếu ckpt mới tụt chất
      lượng trên áo wild / DressCode test (300 cặp `compare_data/dc/`) thì lần sau mới trộn thêm.
    - **Cổng quyết định:** `services/tryon/eval_gate.py --ft <ckpt> --out results/gate_<tên>` — ckpt gốc vs ckpt fine-tune, cả hai mask gốc, 150 ảnh wild
      → trang chấm A/B mù `ab.html` (người dùng chấm, xuất CSV, `--score` tổng hợp theo loại). Chỉ dùng ckpt mới nếu thắng ở quần/đầm và không
      thua ở áo. KHÔNG dựa vào val từ dữ liệu crawl. Đã test luồng với ckpt chạy thử.
    - **Dữ liệu train SẴN SÀNG:** `train_data/deco512/` 6.241 cặp (0 lỗi, 542 MB) → `index_train.jsonl` **5.498 cặp**: nam áo 1.592 / quần 872;
      nữ áo 1.389 / quần-chân váy 1.015 / đầm 630 (nam 2.464 : nữ 3.034); Aristino 830, cắt 743 cặp Aristino vào `index_cut.jsonl`.
    - **SỬA DỮ LIỆU (2026-10-18, kiểm mắt):** (1) nhóm `dress_skirt` của 29CM/Musinsa bị gộp hết vào dress → ~một nửa là CHÂN VÁY bị mask cả
      người (model phải bịa áo). `merge_pairs.py` nay tách theo `sub` (29CM), category_path (Musinsa, sửa lỗi mã hoá), tên → 336 cặp chuyển sang
      lower, mask làm lại. (2) `select_balanced.py` bỏ 120 ảnh "người" thực ra là ảnh cận đồ (mask > 75%) → `index_closeup.jsonl`.
      **index_train.jsonl = 5.465 cặp:** nam áo 1.573 / quần 879; nữ áo 1.369 / quần + chân váy 1.351 / **đầm 293 (thiếu)**. Đang crawl tiếp 29CM để bù đầm.
    - **Laptop (Lenovo Legion Pro 5 16IRX9, i9-14900HX + RTX 4060) bị khoá GPU 780 MHz / ~20 W** dù đã tắt game, dừng crawl/prep, chỉ chạy tải GPU:
      "SW Power Cap" + "SW Thermal Slowdown". Đổi platform_profile (balanced/performance/power-saver) KHÔNG làm đổi thông số EC
      (firmware-attributes lenovo-wmi-other: gpu_nv_ctgp 55, ppt_pl1 70, ppt_pl2 119, cpu_temp 97 giữ nguyên) → EC không nhận lệnh đổi chế độ.
      Lúc rảnh lõi CPU 48–54°C nhưng 1 lõi chạy 4,7 GHz đã lên 96–97°C (= ngưỡng cpu_temp 97). Không có quyền root để chỉnh. Đề xuất: Fn+Q sang
      Performance → nếu vẫn 780 MHz thì khởi động lại → nếu 1 lõi vẫn 97°C thì vệ sinh/tra keo tản nhiệt.
      **ĐÃ SỬA (2026-10-21):** khởi động lại, Fn+Q, tắt turbo CPU đều KHÔNG ăn thua (CPU xuống 65°C mà GPU vẫn 780 MHz/20 W → không phải
      nhiệt thật, là trạng thái kẹt). Sau `sudo systemctl restart nvidia-powerd` + rút/cắm lại sạc → GPU 2.625 MHz / ~98 W, matmul fp16
      15 → 38,5 TFLOPS, hết SW Power Cap/SW Thermal. Log boot ghi sạc "off-line" lúc khởi động → nghi powerd kẹt chế độ pin. Bị lại thì làm 2 bước này.
    - **Chờ người dùng:** thuê GPU Vast (≥ 40 GB, ổ ≥ 60 GB: mỗi lần lưu ~3,3 GB UNet + state.pt ~10 GB). Ước tính 2.000 bước × 32: H100 ~1 h train
      + ~20 ph cài đặt ≈ 3–4 USD; A6000 ~3 h ≈ 2 USD.
    - Sự cố: lỡ ghi đè `~/vton_bench/res/wild/deco_512_s10/log.jsonl` (thời gian từng ảnh của lần chấm mù; ảnh không đổi vì cùng seed). Số tổng 2,4 s
      vẫn còn ở mục 23. Đã chạy lại 150 ảnh: ảnh khớp bản cũ (lệch TB 1/255), VRAM y hệt (2,60 GB), nhưng thời gian 5,28 s/ảnh vì GPU vẫn bị khoá
      780 MHz (SW power cap + SW thermal) DÙ đã tắt game, dừng crawl/prep: CPU vẫn lên 96–97°C chỉ với 1 tiến trình → vấn đề tản nhiệt/chế độ
      quạt của laptop, không phải code. Log mới lưu tên `log_rerun_2026-10-18_GPU_bi_ha_xung.jsonl` + `GHI_CHU.txt`, không dùng để báo tốc độ.

27. **(2026-10-18) FINE-TUNE LẦN 1 (ft1) XONG — Vast H100 NVL 94 GB (Hàn Quốc, instance 56535653, `ssh -p 40461 root@125.130.102.67`, $2,33/h).**
    - Cấu hình: full UNet 859,5M, 2.000 bước × batch 32 (11,7 epoch trên 5.465 cặp `index_train.jsonl`), lr 1e-5, DREAM λ10, CFG drop 0,1,
      aug mask theo dáng 0,5. 1,8 s/bước, VRAM 23,7 GB (24 GB GPU là sát). Loss gần như phẳng 0,050 → 0,049 (t ngẫu nhiên, không có ý nghĩa).
    - Ckpt tải về: `runs/ft1/deco_ft1_final/unet` (bf16, 1,7 GB) + args/train_log/ft.log/dc_metrics. Dùng: `VTON_UNET=runs/ft1/deco_ft1_final`. Đã test
      nạp vào service local OK.
    - **Người dùng không muốn chấm mù mỗi lần train** → cổng tự động: (a) DressCode paired 300 cặp (inference.py + evaluation.py chính thức,
      `scripts/vast/dc_eval.sh`, 512/10 bước) — SSIM↑/LPIPS↓: áo gốc 0,9460/0,0208 → ft1 0,9441/0,0228; quần 0,9307/0,0254 → 0,9296/0,0268;
      đầm 0,8729/0,0452 → 0,8692/0,0475 → tụt NHẸ trên miền DressCode (đúng dự đoán: lệch khỏi miền train gốc), không phải quên nặng.
      (b) wild 150 (Tstars + VTONQA, ảnh `results/gate_ft1/{orig,final,step1000}`, `scripts/vast/gate_infer.py`, ảnh orig khớp chấm mù v2 lệch 1,1/255):
      Claude xem 36 mẫu khác nhau nhiều nhất (KHÔNG mù — biết bên nào): **ft1 thắng 10, gốc thắng 4, ngang 22.** ft1 thắng chủ yếu ở QUẦN/ĐẦM đổi dáng
      và đúng màu (#79, #74, #93 đầm; #40, #120, #129, #30, #63, #122 quần/váy; #101). Gốc thắng ở ÁO: ft1 giữ tay áo dài cũ khi thử áo cộc (#11, #33),
      và 1 quần (#64), 1 jeans (#52). → Đề xuất: **dùng ft1 cho lower/dress, giữ ckpt gốc cho upper** (chờ người dùng xác nhận + xem nhanh 10–15 ca).
    - Người dùng chỉ chấm mù đầy đủ MỘT lần ở cuối cho model chốt (số liệu người cho báo cáo).
    - **NGƯỜI DÙNG CHỐT (2026-10-21, sau khi tự xem 36 mẫu): dress → ft1; lower tách: chân váy → ft1, quần/quần short → GỐC;
      upper → GỐC.** Nếu bắt buộc một model cho cả lower thì giữ GỐC (chưa đủ bằng chứng thay). Claude chấm lại 15 mẫu lower (không mù,
      ảnh cắt phóng to): chân váy ft1 4 – gốc 2 – hòa 2 (ft1 thắng #120, #51, #48, #62 yếu; gốc thắng #37, #124); quần ft1 2 – gốc 2 – hòa 3
      (ft1 thắng #40, #129 đúng màu; gốc thắng #54, #52 — ft1 XOÁ ống quần thành chân trần, lỗi nặng). Dress ft1 ~6 – gốc 0; upper gốc 2
      (#11, #33 tay dài) – ft1 0. → Khớp quyết định. Hệ quả triển khai: service phải nhận loại con (chân váy vs quần) → dữ liệu sản phẩm
      cần trường này (bàn với Vinh); nạp 2 UNet (+~1,7 GB bf16) hoặc đổi qua lại — chưa làm.

28. **(2026-10-18) Kế hoạch train tiếp (đề xuất, CHỜ người dùng chốt).** Người dùng đã Destroy máy Vast 56535653.
    - **ft2 (nên làm):** thêm đầm từ đợt crawl 29CM mới (crawl lần 3 xong: 40.591 sp, ~5.000 sp mới CHƯA classify/ghép cặp — chạy lại
      classify_worn_flat → filter_pairs → classify_siglip → apply_siglip_filter → merge_pairs → prep_deco_data → select_balanced, đều ở local);
      kiểm tra lỗi tay áo của ft1 (giả thuyết: ảnh Hàn mặc áo dài tay bên trong áo phông → model học giữ tay dài) rồi lọc trước khi train.
      Mục tiêu: một model thắng cả áo lẫn quần/đầm → web dùng một ckpt.
    - **Ablation cho báo cáo (nên có):** cùng dữ liệu ft2, đổi 1 tham số: `--aug_p 0` (không tăng cường mask theo dáng) và/hoặc 25% dữ liệu.
      Chạy liền trên CÙNG lần thuê với ft2. Mỗi lần ~1 h H100 ≈ 2,5–3,5 USD; tổng ~8–10 USD.
    - Nếu thiếu thời gian: dùng ft1 cho lower/dress + ckpt gốc cho upper; sau tuần này chuyển sang SigLIP2.
    - Báo cáo tiến độ cho GVHD: mới có Tuần 1 (`BAO_CAO_TIEN_DO_TUAN_1.docx`, 04/10); CHƯA viết báo cáo Tuần 2–3 (so sánh/chấm mù, chốt DeCo,
      dữ liệu crawl, fine-tune ft1). → **ĐÃ VIẾT (19/10): `BAO_CAO_TIEN_DO_TUAN_2_3.docx`** (8 trang; script `scripts/report/build_bao_cao_tuan_2_3.js`,
      hình `results/bao_cao_tuan23/`). Chia: Tuần 2 = dữ liệu + so sánh 3 model + ràng buộc 8 GB/khảo sát; Tuần 3 = chấm mù + chốt DeCo, dữ liệu
      châu Á, service + ft1. Bỏ các việc làm lại/râu ria theo yêu cầu người dùng. 3 câu xin ý kiến: đổi model nền vs đề cương, phạm vi, cách đánh giá.
    - Ghi chú dữ liệu cho ft2 (thấy khi chọn hình minh hoạ): có cặp quần chụp TỪ SAU LƯNG (luật "quay mặt trước" chưa áp cho quần) và nhiều ảnh
      áo mặc nhiều lớp (phong cách Hàn) → lọc trước ft2.

29. **(2026-10-19) Người dùng yêu cầu: báo cáo + code KHÔNG ghi việc do AI làm/viết.** Người dùng xác nhận: 2 file `chamu_Codex.csv`,
    `chamu_Codex_blind.csv` là do HAI NGƯỜI KHÁC chấm (chỉ đặt tên như vậy), KHÔNG phải AI — Claude từng đoán nhầm theo tên file. Báo cáo Tuần 2–3
    ghi "3 lượt chấm độc lập do 3 người (người dùng + 2 người được nhờ)", số theo đa số 3 lượt như mục 23 (DeCo 72/86/62/68…).
    Comment xlsx đổi tác giả sang tên người dùng. Trang `results/blind_v2_share/` (có code runtime window.claude của trang chia sẻ) chuyển ra
    `~/vton_bench/archive_khong_nop/` (không xoá). Kết quả "36 mẫu khác nhau nhiều nhất" (mục 4.3 báo cáo) do Claude xem → người dùng tự xem lại
    `results/gate_ft1/36_mau_{1,2,3}.jpg`. File nội bộ (PROJECT_STATUS.md, CLAUDE.md, .claude/) giữ, loại ra khi nộp.

30. **(2026-10-21) ĐANG LÀM dữ liệu ft2** (người dùng: train tiếp + làm sạch, không dừng ở ft1). Kiểm ngẫu nhiên 48 cặp train: ~3 lỗi (~6%) →
    lọc chung thêm ít lợi; nhắm 2 lỗi của ft1.
    - `scripts/data/body_coverage.py` (DensePose + SCHP): tỉ lệ da trên cẳng tay/đùi/ống chân + hướng người (torso_a cao ≈ chụp sau lưng —
      kiểm mắt bắt đúng ảnh quần chụp lưng). Dùng cho cả lọc dữ liệu lẫn cổng so model.
    - `merge_pairs.py` thêm `sub` (lower: skirt/shorts/pants) và `sleeve` (upper: short/long/sleeveless/None) từ tên/danh mục; hanbok → other.
      Bộ hiện tại: lower pants 1.863 / skirt 361 / shorts 106; upper long 2.022 / short 1.048 / sleeveless 82 / không rõ 465.
    - **Cổng tự động `services/tryon/gate_metrics.py`** (nhãn tay áo 50 áo wild: `labels_sleeve_upper.json`, 21 áo cộc; quần dài = 14 mẫu
      pants/maxi): GỐC tay dài 0/21, chân trần 1/14 [#47]; **ft1 tay dài 2/21 [#11, #33], chân trần 3/14 [#47, #52, #54]** — khớp đúng ca nhìn mắt.
      Tiêu chí ft2: cả hai ≤ GỐC, giữ phần thắng đầm, DressCode không tụt thêm.
    - **DỮ LIỆU ft2 XONG (21/10, 3h30).** 29CM: 7.904 cặp ghép → lọc 2 lớp → 6.043 (trước 1.919). Tổng `pairs_final_all.jsonl` 10.429;
      `train_data/deco512/` 10.365 cặp (892 MB). **`index_train.jsonl` = 5.949 cặp:** nam áo 1.570 / quần 879; nữ áo 1.308 / lower 1.513
      (quần 763, chân váy 633, short 117) / **đầm 679 (trước 293)**; nam:nữ 2.449:3.500. Bản ft1 giữ ở `index_train_ft1.jsonl`.
      `select_balanced.py`: giới hạn nữ 3.500 (giữ hết đầm/chân váy/short), bỏ 43 cặp áo cộc mà tay bị che (`index_layered.jsonl`).
    - Kiểm mắt các luật (21/10): **mặc lớp trong dài tay HIẾM (~1% áo cộc)** → có lẽ KHÔNG phải nguyên nhân chính lỗi tay dài của ft1;
      luật "quần dài lộ ống chân" KHÔNG dùng (SCHP nhận quần trắng/xám nhạt là da) — lưu ý cổng `chan_tran` cũng có thể báo nhầm với quần
      sáng màu → xem mắt các mẫu bị đánh dấu; luật "chụp sau lưng" theo DensePose KHÔNG dùng (~10% đúng, ảnh cắt từ eo bị nhận nhầm; ảnh lưng
      thật ~0,5–1%). Nhãn tay áo: ưu tiên TÊN sp (29CM xếp áo "LONG SLEEVE" vào danh mục 반소매). Đầm mới kiểm 24 mẫu: ~1–2 lỗi (ảnh cận
      tay áo, bộ 2 món), nhiều yếm/váy yếm mặc ngoài áo thun.
    - **Sửa trộn lower (21/10):** bản đầu giữ hết chân váy/short → quần giảm còn ~1.595 và chân váy+short lên 33% lower (ngược hướng cần, vì
      ft1 thua ở quần). Nay `--max_skirt_short 450`, phần còn lại chia đều áo/quần dài. **index_train.jsonl cuối = 5.949 cặp: áo 2.756,
      quần dài 2.017 (ft1 1.777), chân váy 385 + short 112 (20% lower, như ft1), đầm 679 (ft1 293).**
    - Chạy thử local `train_deco.py` 20 bước (attn) trên index mới: OK (4,7 GB). `scripts/vast/train_deco.sh` thêm biến RUN/EXTRA.
      ft2 PHẢI giống ft1 trừ dữ liệu: init ckpt gốc DressCode-512 (KHÔNG từ ft1), BS=32 ACCUM=1, 2.000 bước, lr 1e-5, aug_p 0,5.
      Ablation: RUN=ft2_aug0 EXTRA="--aug_p 0".
    - **Tiêu chí cổng ft2:** `gate_metrics.py` tay_dai_con_lai và chan_tran ≤ GỐC (0/21, 1/14); đầm: DressCode-300 SSIM/LPIPS đầm không tệ
      hơn ft1 + xem ~12 ảnh đầm wild khác nhiều nhất; xem mắt MỌI ca bị đánh dấu. (#47 bị đánh dấu ở cả GỐC và ft1 là lỗi THẬT: quần
      jeans ống rộng → ra chân váy, chân mang tất đen bị đo là da.)
    - **Lọc thêm (22/10): `cloth_person`** trong apply_siglip_filter.py (ảnh ĐỒ có P(người) ≥ 0,5: ảnh người cắt từ eo/chân + trang chữ
      "customer center"/"washing tip" của 29CM — kiểm 48 cặp ngẫu nhiên thấy lọt) → bỏ 228 cặp toàn bộ. **index_train.jsonl CHỐT = 5.919 cặp:**
      nam áo 1.553 / quần 866; nữ áo 1.194 / lower 1.644 (quần 1.194, chân váy 381, short 69) / đầm 662. Kiểm 48 cặp ngẫu nhiên mới: ~3 lỗi
      (~6%: ảnh đồ là hộp/bộ 3PACK của Aristino, 1 cặp lệch màu biến thể) — các loại lỗi lẻ, lọc tiếp ít lợi → đủ để train.
    - **ĐANG TRAIN (22/10, ~01:40):** người dùng nạp tiền, cho Claude tự thuê + tự Destroy. vastai CLI ở `.venv/bin/vastai` (API key đã đặt).
      Máy: RTX PRO 6000 Blackwell Max-Q 96 GB (Nhật), offer 57038316 → **instance 57095926**, $1,276/h, `ssh -p 39372 root@ssh5.vast.ai`
      (cổng direct không vào được). Điều phối `/workspace/run_ft2_all.sh` (bản local: scratchpad `run_ft2_all.sh`): ft2 → ft2_aug0 →
      DressCode-300 → wild150 (gate_infer); trạng thái `/workspace/status.txt`. Tốc độ đo: 2,77 s/bước (H100 NVL 1,8) → ~92 ph/lần train,
      dự kiến xong cả ~05:20. Ảnh/điểm GỐC + ft1 đã có ở local, không chạy lại.

31. **(2026-10-22) KẾT QUẢ ft2 + ablation — máy ĐÃ DESTROY (05:15), tốn $4,97** (RTX PRO 6000, 2,83 s/bước, ~3,4 h).
    - File: `runs/ft2/final`, `runs/ft2_aug0/final` (fp32 3,4 GB mỗi cái), `runs/ft2/dc_metrics/`, log ở `runs/ft2/`; ảnh wild
      `results/gate_ft2/{ft2,ft2_aug0}` (+ symlink orig, ft1), `results/gate_ft2/body_coverage.json`.
    - `gate_metrics.py`: GỐC tay dài 0/21, chân trần 1/14 [#47]; ft1 2/21 [#11, #33], 3/14 [#47, #52, #54];
      **ft2 2/21 [#2, #11], 2/14 [#52, #54]; ft2_aug0 GIỐNG HỆT ft2.** Xem mắt: #2 báo nhầm (4 model như nhau) → ft2 thật 1/21;
      ft2 SỬA được #33 (tay áo) và #47 (ra đúng quần jeans ống rộng, cả GỐC lẫn ft1 ra chân váy) nhưng vẫn xoá ống quần #52, #54.
    - DressCode-300 (SSIM/LPIPS): áo GỐC .9460/.0208, ft1 .9441/.0228, ft2 .9441/.0230; quần .9307/.0254, .9296/.0268, .9305/.0271;
      đầm .8729/.0452, .8692/.0475, .8693/.0484. aug0 ≈ ft2.
    - ft2 vs ft1 trên 16 ảnh đầm/chân váy wild khác nhau nhiều nhất (Claude xem, không mù): ft2 hơn #81, #62; ft1 hơn #93 (ft2 ra sai
      màu đầm đen → xám); còn lại ngang.
    - **Kết luận:** ft2 KHÔNG qua cổng (vẫn tệ hơn GỐC ở quần và áo, mẫu nhỏ 14/21 nên chênh 1 ca là nhiễu); ngang ft1 ở đầm/chân váy.
      **Ablation: tắt tăng cường mask theo dáng (aug_p 0) KHÔNG đổi gì** → không phải nguyên nhân lỗi xoá quần (kết quả âm, ghi báo cáo).
      Thêm/sạch dữ liệu (đầm 293→662) cũng không cải thiện rõ → fine-tune toàn UNet trên ảnh crawl đã chạm trần với cách làm hiện tại.
      Đề xuất: giữ phân công FT1 cho đầm/chân váy, GỐC cho áo/quần (mục 27); dừng train thử đồ, chuyển SigLIP2. CHỜ người dùng chốt.

32. **(2026-10-25) Người dùng nghi "train sai cách" → rà lại code + kiểm thực nghiệm. KẾT LUẬN: code train KHÔNG sai; lỗi nằm ở PHƯƠNG PHÁP
    train cặp (paired) không dạy được đổi độ dài đồ (ngắn → dài).**
    - Có source suy luận chính thức (`~/vton_bench/deco_src`, commit d57a40e); README + issue #1 xác nhận tác giả KHÔNG phát hành code train
      → `train_deco.py` là bản viết lại. Đối chiếu từng dòng với paper (Eq. 1, 4, 6, 9–10; bảng 5) và `decovton/pipeline.py`: khớp (đầu vào
      9 kênh, nửa đồ thêm nhiễu cùng t, bỏ đồ 10% = 0 cả z_t lẫn z_0 đồ, loss chỉ nửa người, DREAM ω=(1−ᾱ)^(λ/2) chỉ sửa nửa người, λ 10,
      lr 1e-5, wd 1e-2, clip 1, bf16). Khác paper: batch 32 (paper 128), 2.000 bước (paper 32k, nhưng mình init từ ckpt đã train).
    - Kiểm forward (`scripts/train/check_forward.py`, `check_forward_variants.py`, log `results/check_forward/`): ckpt GỐC qua đúng forward
      của train_deco: loss DressCode 0,027 < crawl 0,047 (đúng miền thấp hơn); đổi cách nối nửa đồ (bỏ z_t đồ / bỏ z_0 đồ / đồ sạch không
      nhiễu) đều làm loss TĂNG → forward khớp cách ckpt được train. ft2 giảm loss trong mask trên DressCode test (chưa từng thấy)
      0,109 → 0,098 và crawl 0,133 → 0,109 → train CÓ tác dụng lên mục tiêu tái tạo cặp.
    - Xem 14 ca quần dài (`results/check_forward/pants14.jpg`): mọi ca hỏng (#47, #52, #53, #54) là người đang mặc đồ NGẮN (short/váy/tất
      cao/bốt) → thử quần DÀI; ca người mặc quần/váy dài đều ổn. #53 hỏng ở cả 3 model mà gate_metrics không bắt (bốt đen không bị đo là da).
      AutoMasker bảo vệ tất/giày/bốt → mask dừng ở gối, không model nào vẽ đủ ống quần (lỗi tiền xử lý, web thật sẽ gặp).
      Dữ liệu train toàn ảnh studio đứng thẳng, đồ cũ = đồ mới → model học "đồ kết thúc ở chỗ ngoài mask lộ da" (rò rỉ thông tin của train
      cặp). Tài liệu: adaptive mask (arXiv 2403.08453), CrossVTON (2502.14373), BooW-VTON (CVPR 2025), CCVTON (CVPR 2026).
    - Ảnh đồ trong bộ wild: nhiều ảnh là người mẫu mặc (Tstars), còn dữ liệu train đã LỌC BỎ ảnh đồ có người → cần hỏi web thật dùng ảnh
      đồ loại nào. Không phải nguyên nhân chính của lỗi quần (ca thành công #40, #41, #44, #56 cũng là ảnh người mẫu).
    - CHỜ người dùng: (1) web dùng ảnh sản phẩm trải phẳng hay ảnh người mẫu; (2) chấp nhận hạn chế "ngắn → dài" (ghi báo cáo) và chuyển
      SigLIP2, hay thử sửa (mask kéo tới mắt cá khi biết sản phẩm là quần dài — không cần GPU thuê; hoặc dữ liệu cặp chéo độ dài — tốn, rủi ro).

33. **(2026-10-25) Tăng độ chính xác KHÔNG cần train thêm — đã sửa service.**
    - **Mask quần dài (Claude xem, KHÔNG mù — người dùng cần tự xem lại):** 14 ca quần dài × 3 seed (42/1/2), mask gốc vs `shape_mask`
      (kind=pants, hem=maxi). Ảnh đúng đường chạy của web (có dán lại ảnh gốc): `results/check_forward/quan_dai_service_goc_vs_mask_3seed.jpg`
      (5 ca chính, ảnh lớn); cả 14 ca: `quan_dai_base_vs_shape_3seed.jpg`. Ổn định qua cả 3 seed: TỐT hơn #47, #52, #53, #54 (người mặc đồ
      ngắn → quần dài), TỆ hơn #44 (chân giơ cao thành chân váy/chân trần), #129 giày đổi màu nhẹ; còn lại như nhau. Lưu ý: mask chỉ đổi
      ~2–8% điểm ảnh (thêm vùng ống chân/tất/bốt, bỏ vùng bàn chân) — ảnh hưởng lớn hơn cỡ thay đổi; cơ chế chưa rõ, chỉ có bằng chứng
      thực nghiệm (n nhỏ). Kết luận 18/10 ("shape_mask 0 ca tốt hơn") không đúng với quần dài (lần đó so ảnh khác đường chạy). Váy/đầm vẫn
      để mask gốc (chưa có bằng chứng). Đổi sang đồ NGẮN hơn (quần dài → short/váy ngắn): mask không sửa được (model không xoá đồ cũ) → hạn chế.
    - **Service (`services/tryon/app.py`, `tryon.py`):** thêm trường tuỳ chọn `kind` (pants|skirt|dress) + `hem` (mini|knee|midi|maxi),
      giá trị sai → 400; quần dài → shape_mask. (ĐÃ THAY bằng 1 ckpt duy nhất ở mục 34) Định tuyến ckpt theo quyết định 21/10: đầm + chân váy (kind=skirt) → ft1 (biến
      `VTON_FT_UNET=../../runs/ft1/deco_ft1_final`), áo + quần → GỐC; header `X-Tryon-Ckpt`. Kiểm: ảnh khớp ảnh cổng của đúng ckpt
      (lệch 2–4/255, so với ckpt kia 6–28/255); gọi API thật OK; 2,2 s/ảnh. **Chỉ 1 UNet trên GPU** (người dùng hỏi sao phải 2 model):
      trọng số 2 ckpt giữ ở RAM (pinned, ~3,4 GB RAM), đổi loại thì chép trọng số vào UNet (~0,14 s) → VRAM đỉnh 3,4 GB alloc / 4,3 GB
      reserved (bản nạp 2 UNet: 5,1 / 6,1 GB). Gọi không có
      kind/hem → như cũ (nhưng chân váy khi đó dùng ckpt GỐC).
    - **Cần:** dữ liệu sản phẩm có loại con + độ dài (bàn với Vinh). Nên dùng ảnh sản phẩm TRẢI PHẲNG: ảnh người mẫu làm model chép cả áo
      của người mẫu (#52, #54).
    - Còn lại chưa làm: bộ ảnh demo chọn sẵn mỗi loại (được chọn seed đẹp nhất, nhưng báo cáo phải ghi rõ; số liệu báo cáo vẫn là chấm mù
      1 seed); DressCode-1024 (đẹp hơn trên DressCode, LPIPS quần 0,072→0,060, ~13 s/ảnh) chỉ hợp để render sẵn ảnh demo.

34. **(2026-10-25) NGƯỜI DÙNG: chỉ dùng MỘT model fine-tune của đồ án, không dùng ckpt gốc → chọn `runs/wise_ft2/a07`.**
    - Cách làm: trộn trọng số (WiSE-FT, Wortsman et al. CVPR 2022) W = W_gốc + α·(W_ft2 − W_gốc), script `scripts/train/merge_wise.py`
      (chạy lại ra đúng từng bit). ft2 chỉ lệch gốc 1,07% (chuẩn L2) → α = 0,7 giữ 70% phần học thêm. Không cần thuê GPU.
    - Cổng tự động (`results/gate_wise/`, `gate_metrics.py`, mask gốc): tay áo dài còn lại GỐC 0/21, ft2 2/21, **a05 0/21, a07 0/21**;
      chân trần GỐC 1/14, ft2 2/14, a07 2/14 (#52, #54) → với mask quần dài (mục 33): **a07 0/14** (gốc 0, ft2 0, ft1 2).
    - Xem mắt (Claude, KHÔNG mù — `results/gate_wise/so_sanh_orig_ft2_a05_a07.jpg`, `results/gate_mask_quan/so_sanh_goc_ft2_a07.jpg`):
      a07 giữ phần thắng của ft2 ở đầm/chân váy (#79, #74, #93, #81, #120, #48, #62) và màu quần (#40, #129), sửa #11 (tay dài của ft2),
      sửa lỗi ft2 ở quần #126 (nửa đỏ nửa xanh) và #56 (chép sọc áo người mẫu); a05 trộn lẫn hai đồ ở #120, #48, #62 → kém a07.
      Còn lỗi chung mọi ckpt: #44 (giơ chân), #129 giày hồng.
    - DressCode-300 chạy LOCAL (`results/dc_local/`, inference.py + evaluation.py chính thức; GỐC chạy lại khớp số Vast ±0,0003):
      SSIM/LPIPS áo GỐC .9460/.0210 → a07 .9456/.0219 (ft2 .9441/.0230); quần .9304/.0255 → **.9326/.0255** (ft2 .9305/.0271);
      đầm .8732/.0451 → .8722/.0461 (ft2 .8693/.0484) → a07 quên ít hơn ft2 rõ, gần như ngang GỐC.
    - Lưu ý cho báo cáo: α chọn trên chính bộ wild 150 → có thiên lệch chọn; số chính thức phải từ lần chấm mù CUỐI trên ảnh mới.
    - Service đã đổi: mặc định `runs/wise_ft2/a07` (biến `VTON_UNET` để đổi), BỎ định tuyến 2 ckpt; giữ mask quần dài (kind/hem).
      Kiểm: ảnh khớp ảnh cổng a07 (lệch 2–4/255), ~2,0–2,4 s/ảnh, VRAM 3,4 / 4,3 GB.

35. **(2026-10-25) NGƯỜI DÙNG TRẢ LỜI 3 câu (thay GVHD) + số liệu phạm vi.**
    - (1) Được đổi mô hình nền IDM-VTON → DeCo-VTON; ghi vào **báo cáo Tuần 4** (báo cáo Tuần 2–3 đã viết xong, không sửa).
    - (2) Phạm vi = **quần áo luxury châu Á**; người dùng được quyền GIỚI HẠN loại đồ (web của mình): trong đồ án ghi rõ chỉ train /
      fine-tune / hỗ trợ các loại đã chọn. Đồ truyền thống vẫn loại.
    - (3) Người chấm chỉ ở các mốc QUAN TRỌNG (chấm mù cuối cho model chốt); mốc trung gian dùng chỉ số tự động + Claude xem (ghi rõ không mù).
    - **Số liệu để chọn phạm vi** (tỉ lệ "dùng được" của DeCo GỐC theo đa số 3 lượt chấm mù v2, wild 150; tư thế đo bằng Keypoint R-CNN,
      `results/xem_lai_a07/pose_wild150.json`: "đứng" = 2 chân thấy rõ, gối duỗi > 150°, đùi gần thẳng đứng):
      | | Đứng thẳng | Tư thế khó (ngồi/xổm/bắt chéo/giơ chân) | Không thấy chân |
      |---|---|---|---|
      | Áo | 27/31 = 87% | 8/9 = 89% | 8/10 = 80% |
      | Quần/chân váy | 21/31 = **68%** | 7/15 = **47%** | 3/4 |
      | Đầm | 26/32 = **81%** | 6/13 = **46%** | 2/5 |
      Bỏ loại đồ ngoài catalog luxury (đồ ngủ, đồng phục, trẻ em, sườn xám/hán phục, đồ yoga/thể thao, áo choàng…, 24 mẫu) chỉ đổi
      73% (trong) vs 67% (ngoài) → **giới hạn LOẠI ĐỒ ít tác dụng; giới hạn ẢNH NGƯỜI (đứng thẳng, thấy toàn thân khi thử quần/đầm)
      tác dụng lớn.** Số này là của ckpt GỐC; a07 chưa được người chấm.

36. **(2026-10-25) Người dùng: phạm vi OK (mục 35); cải thiện tiếp + được phép fine-tune lần 3 (tài khoản còn tiền). Phân tích lỗi a07.**
    - Ca lỗi a07 TRONG phạm vi (đồ catalog + người đứng thẳng, 51 mẫu quần/chân váy/đầm, `results/xem_lai_a07/inscope_dung_*.jpg`,
      Claude xem, không mù): đầm gần như ổn hết; lỗi còn lại tập trung ở **quần ↔ chân váy/short khi người đang mặc QUẦN DÀI**
      (#55, #60, #63, #65, #123, #124, #125; #62 đầm dài → chân váy ngắn): model vẽ ra quần thay vì váy/short. GỐC, ft1, ft2, ft2_aug0
      đều lỗi y như vậy (`results/xem_lai_a07/aug_vs_noaug_doi_dang.jpg`) → không phải do tham số train của mình.
    - Mask theo dáng chân váy (shape_mask kind=skirt) trên a07, 15 ca × 3 seed (`results/xem_lai_a07/skirt_shape_a07.jpg`): sửa được #62
      (3/3), #65 một phần (váy ngắn nhưng vẫn còn ống quần cũ bên dưới), còn lại không đổi, #67 tệ hơn 1/3 seed → KHÔNG đưa vào service.
    - Kết luận: lỗi "đang mặc quần dài → thử váy/short" là giới hạn của cách train theo cặp (cả DressCode 48k cặp của tác giả cũng
      vậy); sửa thật cần dữ liệu cặp chéo loại (CrossVTON, BooW-VTON) — ngoài sức 5 tuần. Đề xuất đưa vào ĐIỀU KIỆN ẢNH: thử chân váy/
      short thì dùng ảnh đang mặc đồ ngắn/váy (chân lộ); thử quần dài thì đã có mask quần dài.
    - ft3 (đề xuất, CHỜ GO): mục tiêu nhỏ hơn — bớt "quên" (DressCode) + mạnh hơn ở chân váy/short. Thay đổi so với ft2: trộn ~25%
      DressCode mỗi batch; bỏ giới hạn chân váy + short (lấy hết); aug_p = 0 (ablation: không tác dụng); giữ lr 1e-5, 2.000 bước × 32,
      DREAM 10; sau đó trộn trọng số α 0,5–0,8 như a07 và chọn bằng DressCode-300 + cổng tự động + ca chân váy. Ước tính ~2 h GPU
      (RTX PRO 6000 ~1,3 USD/h hoặc H100 ~2,3 USD/h) ≈ 3–5 USD. Kỳ vọng: cải thiện NHỎ, có thể không hơn a07.

37. **(2026-10-26) Thử 2 cách KHÔNG cần train + giữ sản phẩm cho chấm mù cuối.**
    - 51 ca trong phạm vi, seed 42, đúng đường chạy service (`results/xem_lai_a07/levers_*.jpg`, Claude xem, không mù): mask AutoMasker
      ở độ phân giải gốc (768×1024 rồi thu) lệch TB 3,4/255 so với hiện tại, +0,3 s; 20 bước lệch 4,9/255, +~70% thời gian. Không thấy
      cải thiện có hệ thống (vài ca khác nhau kiểu đổi seed: #62 20 bước tốt hơn, #136 khác tay áo) → GIỮ 10 bước, mask 512.
      (GPU lại bị khoá 570 MHz / SW power cap lúc đo → thời gian tuyệt đối 7 s/ảnh KHÔNG đại diện; sửa: restart nvidia-powerd + cắm lại sạc.)
      **Đã sửa (26/10, người dùng làm):** GPU 2.640 MHz khi tải, matmul fp16 31,8 TFLOPS; service a07 đo lại **2,08 s/ảnh** (mask 0,20 s +
      sinh 1,83 s, trung bình 8 ảnh áo/quần/đầm, ảnh gốc độ phân giải đầy đủ, có dán lại).
    - Xem cả 150 mẫu GỐC vs a07: ca GỐC hơn a07 ít và rải rác (áo gần như giống hệt; a07 hơn ở #17 màu áo), không thấy kiểu "quên" lặp lại.
    - **Đã giữ riêng sản phẩm cho chấm mù cuối** (`results/final_blind/reserved_products.jsonl`, 137 sp chưa train, seed 2026): áo nam 25 /
      nữ 25, quần dài nam 15 / nữ 15, chân váy 40, short nữ 10 / nam 5, đầm 2 (đầm còn lại lấy ảnh đồ Tstars chưa dùng). KHÔNG được đưa
      các id này vào train (select_balanced.py phải loại nếu đổi index).

38. **(2026-10-26) ft3 XONG + CHỌN `runs/wise_ft3/a07` làm model của đồ án (thay a07 của ft2).**
    - Train: Vast RTX PRO 6000 Blackwell Max-Q 96 GB (Pháp, instance 57704049, ~1,44 USD/h), 2.000 bước × 32, 2,95 s/bước, VRAM 23,7 GB;
      ĐÃ DESTROY sau khi tải ckpt (sha256 khớp). Tốn ~3 USD (+ 1 máy A800 lỗi tải docker, destroy ngay); số dư Vast còn 2,43 USD.
    - Giống ft2, CHỈ đổi dữ liệu: thêm `train_data/dc512/` = 2.000 cặp DressCode TRAIN (áo 700 / quần 700 / đầm 600, seed 42, qua đúng
      prep_deco_data.py) ≈ 25% mỗi batch (`DATA="data/deco512 data/dc512"`, `scripts/vast/train_deco.sh` thêm biến DATA). Sản phẩm giữ
      cho chấm mù cuối không bị đụng. File: `runs/ft3/{final,args.json,train_log.csv,ft.log}`; trộn α 0,7 → `runs/wise_ft3/a07`.
    - **DressCode-300 local (SSIM / LPIPS)** — có trộn DressCode (ft3) vs không (ft2) là ABLATION sạch cho báo cáo:
      | | GỐC | ft2 | ft3 | a07 (ft2) | **ft3_a07** |
      |---|---|---|---|---|---|
      | Áo | .9460/.0210 | .9441/.0230 | .9455/.0212 | .9456/.0219 | **.9463/.0209** |
      | Quần | .9304/.0255 | .9305/.0271 | .9311/.0255 | .9326/.0255 | .9319/**.0251** |
      | Đầm | .8732/.0451 | .8693/.0484 | .8723/.0453 | .8722/.0461 | **.8737/.0443** |
      → trộn DressCode khi train gần như xoá hết phần "quên" (ft3 thô ≈ GỐC); ft3_a07 tốt hơn GỐC ở cả 3 loại.
    - Cổng tự động (mask gốc, `results/gate_ft3/`): tay dài GỐC 0/21, ft2 2, a07 0, ft3 thô 2, **ft3_a07 0/21**; chân trần GỐC 1/14 [#47],
      ft2 2, a07 2 [#52, #54], ft3 thô 1, **ft3_a07 0/14** (kể cả KHÔNG dùng mask quần dài); với mask quần dài: GỐC/a07/ft3_a07 đều 0/14.
    - 51 ca trong phạm vi (Claude xem, không mù; `results/gate_ft3/so_sanh_trong_pham_vi_*.jpg`, `khac_nhieu_nhat.jpg`): gần như giống a07
      (lệch TB 4,2/255); ft3_a07 TỆ hơn ở #79 (đầm trắng thành áo trắng + váy xám), HƠN nhẹ ở #137 (đúng màu xanh hơn); còn lại như nhau.
    - Tiêu chí GO/NO-GO đặt trước: cổng ✓, DressCode ✓ (cả 3 loại tốt hơn a07), 51 ca ≈ hoà (1 tệ / 1 tốt) → **chọn ft3_a07**.
      Service mặc định đổi sang `runs/wise_ft3/a07` (kiểm: khớp ảnh cổng 3–7/255, ~2,0–2,4 s/ảnh, VRAM 3,4 / 4,3 GB). a07 cũ vẫn giữ.

39. **(2026-10-27) ĐÃ DỰNG XONG CHẤM MÙ CUỐI — CHỜ 3 NGƯỜI CHẤM.** (Người dùng: "chọn cách tốt nhất" → GỐC vs ft3_a07 cùng trang,
    ảnh người đời thường.)
    - Thiết kế: mỗi mẫu = ảnh người + ảnh đồ + 2 kết quả A/B (GỐC và ft3_a07, thứ tự ngẫu nhiên từng mẫu), tiêu chí "dùng được / không"
      như v2. Hai bên đi ĐÚNG đường app.py (mask quần dài khi pants/maxi, dán lại ảnh gốc, seed 42) → chỉ khác ckpt.
    - Bộ ảnh (`scripts/data/make_final_blind.py` → `results/final_blind/final_pairs.jsonl`, chốt bằng luật tự động TRƯỚC khi sinh ảnh, seed 2026):
      đồ = 134 sp giữ riêng (bỏ 3: ảnh nhiều món, ảnh chụp lưng, 1 sp trùng 2 shop) + 30 đầm Tstars trải phẳng/treo ngoài wild150.
      Người = Tstars ngoài wild150 (bỏ ComplexPose, trẻ em/thiếu niên), cùng giới tính, quay mặt trước (Keypoint R-CNN); quần/đầm/chân váy/
      short phải "đứng" như mục 35; chân váy/short phải lộ ống chân (< 30% vùng ống chân DensePose mang nhãn vải SCHP — KHÔNG dùng nhãn
      "da chân" vì SCHP coi jean/legging là da). Hết người Tstars hợp lệ mới dùng ảnh người mặc của shop (sp KHÔNG train, KHÔNG giữ riêng).
    - **Kết quả ghép: 142 mẫu** — áo 48 (nam 25/nữ 23), quần dài 30, chân váy 19 (8 người từ ảnh shop), short 14, đầm 31. THIẾU người cho
      21 chân váy + 1 short nam (ít ảnh phụ nữ đứng thẳng lộ chân) → bỏ, không nới luật. Vài ca lọt luật (người mặc áo khoác dài/quần tất/
      váy xẻ dài khi thử đồ ngắn) để nguyên, không chọn tay.
    - Ảnh: `services/tryon/run_final_blind.py` → `results/final_blind/out/{goc,ft3_a07}/` (5,3 s/ảnh lúc chạy — GPU lại bị SW power cap
      0x24, KHÔNG phải số tốc độ để báo cáo; số đúng 2,08 s ở mục 37).
    - Trang chấm: `scripts/data/make_blind_final.py` → `results/final_blind/page/index.html` (gói gửi người chấm: `results/final_blind/cham_mu_cuoi.zip`,
      32 MB, KHÔNG chứa key.json); khoá A/B ở `results/final_blind/key.json`. Xuất CSV có cột rater; bỏ vào `results/final_blind/ratings/` rồi
      `python3 scripts/data/make_blind_final.py --score "results/final_blind/ratings/*.csv"` → bảng GỐC vs ft3_a07 theo loại (đa số 3 người,
      Wilson 95%, McNemar chính xác). Đã thử với CSV giả: chạy đúng.

40. **(2026-10-29) KẾT QUẢ CHẤM MÙ CUỐI — 3 người (Nx Hải, Toan, Vinh), đủ 142 mẫu × 2 ảnh.** "Dùng được" = ≥ 2/3 người.
    | Nhóm | GỐC | **ft3_a07** | GỐC✓ft3✗ | GỐC✗ft3✓ | McNemar p |
    |---|---|---|---|---|---|
    | Tất cả | 63% [55–71] (90/142) | **68% [60–75] (96/142)** | 4 | 10 | 0,180 |
    | Áo | 69% (33/48) | **79% (38/48)** | 0 | 5 | 0,062 |
    | Quần/chân váy/short | 65% (41/63) | 67% (42/63) | 1 | 2 | 1,000 |
    | Đầm | 52% (16/31) | 52% (16/31) | 3 | 3 | 1,000 |
    | Chỉ người Tstars | 63% (85/134) | 67% (90/134) | 4 | 9 | 0,267 |
    - Từng người chấm đều nghiêng về ft3_a07: Nx Hải 106→113, Toan 85→89, Vinh 81→86 (/142). Đồng ý hoàn toàn 3 người: 62% trên 284 ảnh.
    - Đọc đúng: ft3_a07 KHÔNG tệ hơn GỐC ở loại nào, tốt hơn rõ nhất ở áo (+10 điểm %, 5–0 ca bất đồng) nhưng CHƯA có ý nghĩa thống kê
      (p 0,06 áo; 0,18 tổng). Báo cáo ghi "cải thiện nhất quán, chưa đạt mức ý nghĩa với 142 mẫu", không ghi "tốt hơn có ý nghĩa".
    - Điểm yếu thật cho sản phẩm: đầm chỉ 52% dùng được (cả 2 model) → nên ghi là giới hạn + ưu tiên phân tích lỗi đầm nếu còn thời gian.
    - Chốt giữ `runs/wise_ft3/a07` làm model đồ án (không đổi).

41. **(2026-10-29) VIẾT BÁO CÁO TUẦN 4 + SỬA BÁO CÁO TUẦN 2–3** (người dùng yêu cầu rõ sửa Tuần 2–3, dù mục 35 từng ghi "không sửa").
    - `BAO_CAO_TIEN_DO_TUAN_4.docx` (8 trang, 19/10–29/10 gồm đầu Tuần 5; script `scripts/report/build_bao_cao_tuan_4.js`, hình
      `results/bao_cao_tuan4/`): điều chỉnh đề cương (mục 35), bảng kế hoạch vs thực tế, ft2 + ablation aug_p 0 (kết quả âm), rà soát
      nguyên nhân (mục 32), mask quần dài (ghi rõ không mù, n nhỏ), WiSE-FT a07 (ghi thiên lệch chọn α), ft3 + DressCode-300, chấm mù cuối
      (mục 40, ghi rõ chưa có ý nghĩa thống kê; KHÔNG so với 72% của v2), hạn chế, dịch vụ 2,08 s/ảnh, chi phí ~5 + ~3 USD.
      Người chấm ghi là "em, bạn Vinh và một người ngoài nhóm" (giả định Vinh = Trương Quang Vinh, Toan ngoài nhóm — CẦN người dùng xác nhận).
      Ô trạng thái GIẢ ĐỊNH (cần xác nhận): bàn giao API/dữ liệu sản phẩm với Vinh = "Đang làm"; báo cáo quyển phần Phương pháp = "Chưa làm".
      Mục 2 ghi "Sau khi trao đổi về các câu hỏi ở báo cáo Tuần 2–3, nhóm thống nhất" (mục 35 là người dùng trả lời thay GVHD).
    - `BAO_CAO_TIEN_DO_TUAN_2_3.docx` dựng lại, chỉ sửa chỗ nói quá: tăng cường mask = "thử nghiệm/giả thuyết" (bỏ "đóng góp riêng", cả ở
      câu hỏi mục 5); bỏ "không bị quên" → ghi có quên một phần; 36 mẫu ghi rõ "xem trực tiếp, không chấm mù, chỉ tham khảo"; câu tóm tắt
      ft1 cũng hạ giọng. Giữ nguyên giai đoạn và ngày báo cáo 19/10. Bản cũ: `BAO_CAO_TIEN_DO_TUAN_2_3_BACKUP_19-10.docx` +
      `scripts/report/build_bao_cao_tuan_2_3_BACKUP_19-10.js` (bản docx cũ đã kiểm khớp đúng script, không có sửa tay).
    - Dựng: `npm install docx@9` (repo chưa có node_modules; lần này cài vào scratchpad, chạy với NODE_PATH).

42. **(2026-11-02) Đề cương sửa ĐÃ ĐƯỢC CHẤP NHẬN + nguyên tắc chọn loại đồ.**
    - Người dùng: đề cương đã đổi (IDM-VTON → DeCo-VTON, phạm vi nhiều loại đồ) và được chấp nhận → các câu hỏi chờ GVHD về đề cương
      coi như xong. File `.docx` local vẫn là bản cũ 16/09.
    - Người dùng: loại đồ do mình tuỳ ý chọn (web của đồ án), miễn kết quả tốt nhất.
    - Số liệu chấm mù cuối theo loại (đa số 3 người, GỐC → ft3_a07): áo 69% → **79%** (48); quần dài 67% → 67% (30); chân váy
      63% → 68% (19); short 64% → 64% (14); **đầm 52% → 52% (31)**. Quần/chân váy/short khoảng tin cậy chồng nhau (~65%), chỉ đầm thấp rõ.
      Áo + quần + chân váy + short (bỏ đầm): 67% → **72% [63–80]** (80/111), McNemar 1/7, p 0,070. Chỉ áo + quần dài: 68% → 74% (78), p 0,125.
    - **NGƯỜI DÙNG CHỐT: bỏ đầm, giữ áo + quần (dài + short) + chân váy.** Bỏ thêm short/chân váy không nâng tỉ lệ (cùng ~65%), chỉ làm
      web nghèo đi; chỉ giữ áo (79%) thì mất phần lớn giá trị thử đồ.
    - Đã làm: `services/tryon/app.py` chỉ nhận category upper | lower, kind pants | skirt (đầm → 400); test bằng model giả: upper/
      quần dài/chân váy 200, dress 400. `tryon.py` giữ nguyên (script đánh giá cũ vẫn chạy được đầm). Backend/web: sản phẩm
      norm_cat = dress KHÔNG hiện nút thử đồ — cần báo Vinh.
    - **Cách ghi trung thực trong báo cáo:** phạm vi chọn SAU khi xem kết quả chấm mù cuối trên cùng bộ 142 mẫu → con số 72% bị chọn
      lọc; phải ghi rõ điều này và vẫn báo đủ bảng 142 mẫu (cả đầm). Muốn có số không thiên lệch thì phải chấm lại trên bộ ảnh mới.

43. **(2026-11-02, ghi bù 11-03) Bộ đánh giá tìm kiếm TIẾNG VIỆT + zero-shot SigLIP2 (chạy local 4060).**
    - `scripts/data/make_vn_retrieval_eval.py` → `results/siglip_vn/eval_vn.jsonl`: 2.476 sản phẩm shop VN (nemshop 701, aristino 622,
      canifa 446, biluxury 235, marcfashion 234, torano 153, dottie 85; chicland bị lọc vì tên không có từ loại đồ), 1 ảnh/sp (flat 865,
      first 1.611), q_short = tên đã làm sạch, q_long = tên + mô tả; bỏ trùng tên (giữ sp đầu). KHÔNG được dùng để train; các sp cùng tên
      bị bỏ (khác màu) cũng KHÔNG được train (rò rỉ).
    - `scripts/siglip_vn_eval.py` (env `~/miniconda3/envs/idvision`). text→image trên 2.476 ảnh, R@1/5/10:
      | Model | q_short | q_short_flat (865) | q_long | VRAM đỉnh | ms/truy vấn |
      |---|---|---|---|---|---|
      | base-256 | 10,0/24,2/35,7 | 4,3/12,9/21,8 | 6,3/15,5/22,5 | 0,9 GB | 6 |
      | large-256 | 9,7/23,1/33,4 | 5,7/14,0/22,4 | 8,2/20,2/28,6 | 1,8 GB | 9 |
      | so400m-384 | 10,5/28,0/37,9 | 3,7/13,3/22,5 | 10,2/25,3/33,4 | 2,5 GB | 10 |
      (file `_n839.json` = lấy mẫu 839 ảnh để so cùng cỡ với test H&M.) So với H&M tiếng Anh R@10 77–82% → khoảng cách chính là
      chữ tiếng Việt + catalog VN, không phải "đồ thời trang". Lưu ý: chấm đúng-đúng-1-sản-phẩm, tên gần trùng nhau nên R@1 đánh giá thấp
      độ hữu ích thật.
    - (11-03) Ảnh H&M pilot KHÔNG còn (nằm trên máy Vast đã huỷ); local chỉ còn `results/siglip_zeroshot/pilot.csv` (chữ) + `articles.csv.zip`.
      Chưa có Kaggle token ở local. → Chờ người dùng chốt dữ liệu train (decision gate 11-03). → ĐÃ GIẢI QUYẾT ở mục 44.

44. **(2026-11-03/04) SigLIP2 SONG NGỮ — TRAIN LOCAL XONG.** Người dùng: "b và c ổn, không quan tâm quá trình, chọn cách chính xác nhất".
    - **Bước 0 — dịch truy vấn Việt → Anh rồi tìm** (`translate_mt.py vi2en` → `eval_vn_en.jsonl`, `results/siglip_vn/translated_en/`):
      q_short R@10 GIẢM (base 35,7 → 23,7; so400m 37,9 → 27,1), q_long tăng (base 22,5 → 30,7; so400m 33,4 → 38,0). → Dịch truy vấn
      không phải lời giải; khó khăn còn nằm ở tên sản phẩm gần trùng nhau, không chỉ ở ngôn ngữ.
    - **Dữ liệu train (không đụng bộ đánh giá):**
      - Phương án (c) Canifa-captions BỎ: sau khi loại mẫu trùng mã (khác màu) + tên trùng bộ đánh giá chỉ còn 23 sp.
      - **H&M**: ảnh lấy từ bản HF `tomytjandra/h-and-m-fashion-caption` (20.491 ảnh, không cần Kaggle) → `HM_caption/`, ghép lại
        `articles.csv` (87% khớp) → 16.405 ảnh train + 860 val tiếng Anh, chỉ quần áo người lớn. Câu tiếng Việt: dịch máy câu chữ
        thường của bản HF rất tệ ("solid black jersey top" → "áo đen rắn hàng đầu") → câu NGẮN sinh theo mẫu từ thuộc tính
        ("áo hai dây nữ màu đen", "quần dài nam kẻ sọc màu be nhạt"); mô tả DÀI = dịch máy `detail_desc` gốc (VinAI, greedy).
      - **Shop VN mới** (crawl_haravan, `VN_shops/haravan_train/`, ≤3 ảnh/sp): ssstein, teelab, dirtycoins, degrey, hades, swe,
        icondenim, clownz, davies, mrsimple, kenta, coupletx, yame, lamerfashion, chuu, cocosin → 15.747 ảnh train. KHÔNG crawl
        nem.vn (cùng hãng nemshop trong bộ đánh giá). Bỏ 11 tên trùng hệt truy vấn đánh giá. `degrey.vn` (150 sp) = val chọn epoch.
    - **Cách train** (`scripts/train/siglip_text_lora.py`): khoá phần ảnh (cache vector ảnh), LoRA r16 phần chữ, sigmoid loss
      (cùng sản phẩm = cặp dương), gradient checkpointing; base batch 256 / so400m batch 128 (256 tràn 8 GB). Mỗi dòng H&M lấy
      ngẫu nhiên 1 trong 4 câu (Anh dài/ngắn, Việt ngắn/ngắn + mô tả). Chọn epoch theo R@10 q_short của val degrey (đạt đỉnh
      epoch 2 cả 2 model; sau đó VN val giảm dần = bắt đầu quá khớp). Lưu ý: val degrey đã bão hoà (R@10 ~96–97 trên 150 sp) → chọn
      epoch chỉ dựa vào 1–2 sp; lần sau chọn theo R@1 hoặc q_long. Mỗi lần train ~30–60 phút, không tốn tiền GPU.
    - **Kết quả trên bộ tiếng Việt 2.476 sp (R@1 / R@5 / R@10):**
      | Model | q_short | q_short_flat (865) | q_long | VRAM cả model | ms/truy vấn |
      |---|---|---|---|---|---|
      | base gốc | 10,0 / 24,2 / 35,7 | 4,3 / 12,9 / 21,8 | 6,3 / 15,5 / 22,5 | 0,9 GB | 6 |
      | base chỉ shop VN — bản thử cũ: 7 shop, 1,9k ảnh, 2 epoch | 11,7 / 31,5 / 43,7 | 5,7 / 20,1 / 30,8 | 6,8 / 19,7 / 28,1 | | |
      | base song ngữ H&M + VN | 13,9 / 34,1 / 45,4 | 7,7 / 25,7 / 35,5 | 8,4 / 25,7 / 36,3 | 0,9 GB | 5 |
      | so400m gốc | 10,5 / 28,0 / 37,9 | 3,7 / 13,3 / 22,5 | 10,2 / 25,3 / 33,4 | 2,5 GB | 10 |
      | so400m chỉ H&M tiếng Anh (kế hoạch cũ) | 12,1 / 30,2 / 41,2 | 5,2 / 16,3 / 26,7 | 12,4 / 29,6 / 40,3 | | |
      | so400m chỉ shop VN (15,7k ảnh) | 17,4 / 39,6 / 50,5 | 8,9 / 25,3 / 36,0 | 17,9 / 40,8 / 52,7 | | |
      | **so400m song ngữ H&M + VN (CHỌN)** | **17,9 / 38,9 / 49,9** | **10,1 / 27,3 / 37,5** | **18,9 / 41,2 / 53,7** | 2,8 GB | 13 |
      File: `results/siglip_vn/ft/*.json` (+ `*_ranks.json` thứ hạng từng truy vấn), log `runs/siglip/*.log`.
      H&M val tiếng Anh (q_short R@10, epoch đã chọn): gốc 86,3 | chỉ VN 86,3 | chỉ H&M Anh 94,5 | song ngữ 94,4.
    - **McNemar (R@10, từng truy vấn):** song ngữ vs GỐC: q_short 477 vs 182 truy vấn, q_short_flat 165 vs 37, q_long 641 vs 140,
      đều p < 0,0001 → cải thiện CÓ ý nghĩa thống kê. Song ngữ vs chỉ-VN: q_short 135 vs 150 (p 0,41), flat 45 vs 32 (p 0,17),
      q_long 175 vs 149 (p 0,16) → KHÔNG khác nhau có ý nghĩa.
    - **Đọc đúng (cho báo cáo):** gần như TOÀN BỘ mức tăng tiếng Việt đến từ ảnh + tên thật của shop VN (học cách shop VN đặt tên),
      KHÔNG phải từ câu tiếng Việt dịch/sinh cho H&M. Phần H&M giúp giữ + tăng tiếng Anh (86 → 94). → Model song ngữ là MỘT model
      tốt ngang nhất ở cả hai ngôn ngữ; KHÔNG được viết "câu Việt dịch cho H&M làm tăng độ chính xác tiếng Việt".
      Luật chọn đặt trước: chỉ-VN KHÔNG hơn ≥ 2 điểm ở flat (36,0 vs 37,5) → **giữ `so400m_all`**.
      (Chạy lại zero-shot so400m để lấy thứ hạng: 38,0 / 22,7 / 33,5 thay vì 37,9 / 22,5 / 33,4 — dao động fp16 trên GPU ~±0,2;
      file json hiện tại và McNemar dùng lần chạy lại.)
    - **Quy tắc mã hoá BẮT BUỘC cho service tìm kiếm** (sai là tụt độ chính xác mà không báo lỗi): truy vấn viết THƯỜNG;
      `padding="max_length", max_length=64, truncation=True` (SigLIP2 train với độ dài cố định, padding động làm lệch vector);
      chỉ nạp text_model fp16 từ `runs/siglip/so400m_all/merged`; vector ảnh catalog = phần ảnh của `google/siglip2-so400m-patch14-384`
      ở 384 px (giống hệt bản merged vì phần ảnh bị khoá) — đã có sẵn cho catalog: `train_data/siglip/catalog_siglip2-so400m-patch14-384.pt`
      (thứ tự = dòng của `pairs_final_all.jsonl`).
    - **Cách ghi trung thực:** chọn so400m vs base và chọn ablation đều nhìn kết quả bộ đánh giá (3 cấu hình chính, báo cáo đủ cả 3);
      epoch thì chọn bằng val riêng. Bộ đánh giá chấm "đúng đúng 1 sản phẩm" nên R@1 thấp hơn độ hữu ích thật (nhiều sp tên gần
      trùng). Shop train khác shop đánh giá → số đo là khả năng tổng quát sang shop mới, đúng tình huống web.
    - **Triển khai:** catalog mã hoá ảnh TRƯỚC (phần ảnh không đổi so với model gốc); lúc tìm chỉ cần phần chữ → có thể chỉ nạp
      text_model. ĐÃ ĐO (so400m_all, fp16, bỏ vision_model): GPU 1,34 GB đỉnh, 13,6 ms/truy vấn; CPU fp32 8 luồng 116 ms/truy vấn.
      Cùng thử đồ 4,3 GB → ~5,6 GB, vừa 8 GB. CHƯA làm service.
    - **Kiểm tra catalog THẬT của web** (`scripts/siglip_catalog_check.py`, `pairs_final_all.jsonl` 10,2k ảnh trải phẳng, ~80% shop Hàn,
      kết quả `results/siglip_vn/catalog_check/`): precision@10 đúng loại gốc 96,0 / song ngữ 91,0; đúng giới tính 68,8 / 79,8.
      Xem ảnh: phần "sai loại" của model train chủ yếu do NHÃN (áo Torano gán norm_cat "other"; giới tính nhiều "?"), top-10 "áo nam"
      / "áo sơ mi nam" đều là áo nam. 10 truy vấn màu/kiểu dáng (top-5 cạnh nhau): cả hai đều tốt; song ngữ kém hơn ở "áo blazer nữ
      màu xám" (lẫn áo lông, áo đen). → Trên catalog Hàn CHƯA chứng minh được model train tốt hơn; báo cáo phải ghi đây là giới hạn
      (số tăng đo trên shop VN). Muốn có số thật trên catalog cần bộ truy vấn có đáp án gắn nhãn tay.
    - **(11-04, ghi TRƯỚC khi chạy) Ablation so400m chỉ shop VN** — so sánh song ngữ+VN ở trên đổi 2 thứ cùng lúc (chữ Việt H&M +
      15,7k ảnh shop VN) → chạy so400m chỉ `vn.jsonl`, cùng cấu hình. Luật chọn đặt trước: CHỈ đổi sang model chỉ-VN nếu nó hơn
      so400m_all ≥ 2 điểm R@10 ở q_short_flat VÀ không kém ở q_short; ngược lại giữ so400m_all. So từng truy vấn bằng McNemar.
    - Giáo trình lý thuyết + cách làm + cách bảo vệ cho phần này: `SIGLIP2_RETRIEVAL_GUIDE.md` (10 bài, có câu hỏi tự kiểm tra).
    - Dung lượng: `HM_caption/` 1,3 GB (parquet đã xoá 11-04 theo yêu cầu người dùng; còn `img/` + `articles/`), `VN_shops/haravan_train/` 8 GB,
      `runs/siglip/so400m_all/merged` 4,3 GB (fp32), `base_all/merged` 1,5 GB. Ablation (`so400m_hm_en`, `so400m_vn`) chỉ giữ LoRA.

45. **(2026-11-05) SERVICE TÌM KIẾM + GỢI Ý `services/search/app.py` (cổng 8002) — XONG, ĐÃ KIỂM TRA.**
    - Người dùng chốt (11-05): còn phải làm ĐỦ 4 tính năng AI theo đề cương: tìm bằng ảnh, gợi ý tương tự, gợi ý phối kèm, chatbot
      stylist. Chatbot dùng **OpenAI** (key đã có trong biến môi trường, package `openai` CHƯA cài). Vector sản phẩm lưu **trong bộ nhớ
      AI service** (KHÔNG dùng pgvector — khác chữ đề cương, báo cáo phải ghi lý do: ~6k sp, nhân ma trận < 10 ms, không phụ thuộc DB).
    - Một service gồm: POST /search/text, POST /search/image, GET /recommend/similar/{id}, GET /recommend/compatible/{id},
      PUT/DELETE /products/{id} (thêm/cập nhật idempotent, lưu file `train_data/siglip/search_index.pt` kèm `model_version`), /health.
      Tài liệu API cho Vinh = docstring đầu file. Chạy bằng env `idvision` (đã cài fastapi/uvicorn/python-multipart):
      `~/miniconda3/envs/idvision/bin/python -m uvicorn services.search.app:app --host 0.0.0.0 --port 8002` (venv thử đồ transformers 4.46 quá cũ cho SigLIP2).
    - Index ban đầu dựng từ `pairs_final_all.jsonl` + vector catalog tính sẵn: 10.201 dòng → 6.116 sản phẩm (bỏ ảnh trùng; 408 sp có
      nhiều ảnh trải phẳng → điểm sản phẩm = ảnh cao nhất). Kết quả không trùng sản phẩm. Đầm/other VẪN có trong tìm kiếm (chỉ thử đồ bỏ đầm).
      ID = `id` của file crawl (duy nhất trên mọi shop) → Vinh NÊN dùng luôn id này làm khoá. Nếu dùng ID khác: phải xoá id cũ rồi mới PUT
      (chỉ PUT thêm → mỗi sp xuất hiện 2 lần, không báo lỗi; đã ghi trong docstring). PUT gửi ảnh TRẢI PHẲNG, không gửi ảnh người mẫu.
    - Lọc: category (upper|lower|dress|other), gender (M|F; sp giới tính "?" vẫn giữ). Giá/tồn kho KHÔNG có trong dữ liệu AI → backend lọc
      trên danh sách trả về (k ≤ 100).
    - Tương tự = cùng loại + cùng giới tính, bỏ chính nó và bản khác màu (gộp theo thương hiệu + tên bỏ [..] (..) đuôi "_..." — luật đơn giản,
      không bắt hết). Phối kèm = áo ↔ quần/chân váy, cùng giới tính, cosine ảnh; đầm/other → []. **Báo cáo phải ghi là BASELINE**: cosine giữa
      ảnh khác loại đo độ giống về hình ảnh, không phải độ hợp nhau thật.
    - **Đã đo THẬT (RTX 4060 8 GB, chạy CÙNG LÚC service thử đồ 8001 + tìm kiếm 8002, gửi thử đồ và tìm bằng ảnh chồng nhau):**
      thử đồ 4,23 GB + tìm kiếm 2,42 GB (nvidia-smi từng tiến trình), cả GPU 6,70 / 8,19 GB → VỪA. Thử đồ 2,2–3,0 s; tìm bằng ảnh
      55–95 ms (cả HTTP, khi thử đồ đang chạy); tìm bằng chữ ~8–9 ms. SEARCH_VISION=cpu đã chạy thử: service còn 1,61 GB, tìm bằng ảnh
      và PUT ~1,2 s, top-1 đúng — dùng khi máy khác thiếu VRAM.
    - **Kiểm tra** `services/search/check_api.py` (chạy khi service đang bật): 20 truy vấn của siglip_catalog_check qua API ra cùng top-10 như
      cách mã hoá lúc đánh giá (vector chữ cos = 1,00000; 3 truy vấn lệch thứ tự do điểm bằng nhau ±0,001); ảnh sản phẩm → top-1 đúng 50/50;
      gợi ý 0 vi phạm ràng buộc; 404/400 đúng; PUT 2 lần cùng id chỉ thêm 1, DELETE trả về như cũ (file index giống hệt byte).
    - **Số tìm bằng ảnh** (`scripts/siglip_image_search_eval.py` → `results/siglip_vn/image_search/result.json`): truy vấn = ảnh người mặc,
      kho = ảnh trải phẳng 6.116 sp (đã kiểm: không ảnh truy vấn nào trùng ảnh trong kho). R@1/5/10 không lọc 41,5 / 61,6 / 69,7; lọc đúng loại 43,1 / 63,7 / 71,9 (áo 48,4 / 70,0 / 77,7;
      quần/chân váy 31,2 / 50,6 / 60,1; đầm 66,1 / 86,7 / 90,6). Phần ảnh bị khoá → đây là số zero-shot của SigLIP2 gốc, KHÔNG phải kết quả
      fine-tune. Ảnh người cùng buổi chụp của shop → LẠC QUAN hơn ảnh người dùng tự chụp. Quần yếu vì ảnh người có cả áo lẫn quần.
    - **Chatbot — thiết kế đề xuất (chưa làm):** dung hoà đề cương (tool calling + 100 kịch bản) với mục 2 (controlled workflow, không agent
      tự do): lần gọi LLM 1 trả intent + tool + tham số (structured output) → code chạy tool (gọi service 8002 / backend) → lần gọi 2 viết
      câu trả lời chỉ dùng product_id tool vừa trả; server loại mọi id không đến từ tool trong phiên; tối đa 1–2 vòng. Giỏ hàng qua interface
      giả cho tới khi có API của Vinh, danh tính lấy từ phiên, không từ LLM. Chính sách + bảng size = file tĩnh (không RAG). Viết 100 kịch bản
      + ràng buộc mong đợi TRƯỚC khi viết prompt. Báo người dùng trước khi chạy ~200 lần gọi đánh giá (hệ thống + baseline).

46. **(2026-11-07) DỮ LIỆU SẢN PHẨM + CHATBOT STYLIST (code xong, chưa chạy LLM).**
    - Người dùng trả lời (11-07): (1) tên người chấm trong báo cáo không quan trọng, ghi thế nào cũng được; (2) dataset tự crawl CHÍNH LÀ dữ
      liệu sản phẩm của web → nhóm AI tự quyết cấu trúc dữ liệu, không cần "thống nhất với Vinh"; (3) bộ ảnh demo để sau, làm hết tính
      năng AI trước. 4 tính năng AI theo đề cương: tìm bằng ảnh ✓, tương tự ✓, phối kèm ✓ (mục 45), **chatbot = phần còn lại**.
    - **`train_data/products.jsonl`** (`scripts/data/build_products.py`): 6.116 sản phẩm = đúng tập id của index tìm kiếm (đã assert). Ghép
      meta crawl theo (source, id). Trường: id, source, name, name_vi, brand, category, sub, gender, price_vnd, price_original, currency,
      price_note, colors, sizes, description, url, images{product, model}, tryon{supported, category, kind, hem}. Giá shop Hàn quy đổi KRW×18
      (ghi trong price_note); colors/sizes/description chỉ shop VN có (null với shop Hàn — KHÔNG điền mặc định). Tồn kho không có → backend.
      Giới tính shop VN "?" → suy từ tên/tag ("Nam"/"Nữ"), còn lại theo shop chỉ bán một giới (aristino/biluxury/torano nam;
      dottie/marcfashion/nemshop nữ) → 0 sản phẩm "?". Index tìm kiếm vẫn giữ giới tính cũ; chatbot lọc lại giới tính theo catalog.
      name_vi của 5.265 sp shop Hàn = null cho tới khi chạy `scripts/data/translate_product_names.py` (LLM, temperature 0, cache
      `train_data/product_names_vi.json`, ước ~0,3 USD với gpt-4.1-mini) rồi build lại.
    - **Chatbot `services/chatbot/`** (cổng 8003, env idvision, cần service tìm kiếm 8002): `app.py` (POST /chat, DELETE /chat/{sid}, /health;
      tài liệu API ở docstring), `tools.py` (đúng 6 tool đề cương: search_products, get_product_detail, get_cart_items, get_compatible_items,
      get_policy, get_size_guide), `data/policy.json` + `data/size_guide.json` (NỘI DUNG DEMO, nhóm sửa lại cho khớp nghiệp vụ thật).
      Cách chạy: vòng tool tối đa 3 lần rồi bắt buộc trả JSON {answer, product_ids} (structured output, temperature 0). Server chỉ giữ id
      do tool trả về trong phiên + có trong catalog (id bị loại trả ở dropped_product_ids). Giỏ hàng do backend gửi kèm request (lấy từ phiên
      đã xác thực) — LLM không truyền user_id, không có tool sửa giỏ. search_products lấy k=100 từ service tìm kiếm rồi lọc giá/giới tính/
      loại con/thử đồ trên catalog. get_size_guide chỉ tra bảng (lệch cân nặng/chiều cao → lấy size lớn hơn), không dự đoán độ vừa.
      Log mỗi lượt: `runs/chatbot/chat_log.jsonl`. Model: biến CHAT_MODEL (mặc định gpt-4.1-mini — CHƯA kiểm được model nào dùng được).
    - Đã kiểm tra KHÔNG cần LLM (LLM giả): tool chạy với service 8002 thật; vòng tool → JSON → server loại id bịa (999999999) đúng.
    - **Đánh giá** (`services/chatbot/eval/`): `make_scenarios.py` → `scenarios.jsonl` 100 kịch bản viết TRƯỚC prompt (tìm 40, phối với sp
      đang xem 14, đọc giỏ 4, phối với đồ trong giỏ 4, chính sách 12, size 10, ngoài phạm vi 8, nhiều lượt 8); chia dev 30 (chỉnh prompt) /
      test 70 (chỉ báo cáo). `eval_chatbot.py`: hệ thống chạy qua đúng endpoint /chat; baseline = 1 lần gọi, cùng ngữ cảnh + danh sách ứng
      viên = mọi sp tool của hệ thống trả về trong kịch bản đó + chính sách + bảng size, không tool, không lọc id. Chỉ số: ProductIdValidity
      (báo cả TRƯỚC lọc = id thô LLM đưa ra, và SAU lọc = 100% theo cách dựng), ConstraintAdherence, Coverage, Groundedness (luật: số tiền
      trong câu trả lời phải khớp giá được cấp / chính sách / số khách nói, ±2%). Màu KHÔNG kiểm tự động được (shop Hàn không có trường màu).
    - **Cấu hình = file `.env` ở thư mục gốc repo** (người dùng yêu cầu 11-07; mẫu `.env.example`, `.env` quyền 600, có trong `.gitignore`).
      `app.py` và `translate_product_names.py` gọi `load_dotenv(override=True)` → .env ĐÈ biến shell (key cũ trong ~/.zshrc, ~/.profile,
      ~/.config/environment.d/openai.conf không còn ảnh hưởng). Đã cài python-dotenv vào env idvision.
    - (11-07) Key mới trong `.env` chạy được. Model chọn: **gpt-4.1-mini**, temperature 0 (gpt-5.x là reasoning, không đặt temperature 0
      được). Repo đã lên GitHub private: https://github.com/Nxhaicr7/DoAnTotNghiep (`.gitignore` bỏ dataset/ckpt/ảnh, giữ products.jsonl).
    - (11-07) Dịch tên xong: 5.265 tên, gpt-4.1-mini, ~242k token vào / 99k ra ≈ 0,25 USD. Prompt lần 1 dính lại chữ Hàn + bịa màu cho
      "[2color]" → sửa prompt; 22 tên còn chữ Hàn được dịch lại → 0 tên còn chữ Hàn, 0 thiếu. Lỗi nhỏ còn lại: bỏ mã sp, vài chữ dịch sai.
    - **(11-07) Dev 30 lần 1 (baseline cũ):** hệ thống 100% mọi chỉ số; baseline (ứng viên = kết quả tool của hệ thống) Coverage 90%,
      còn lại 100% → baseline đó SUY BIẾN (ứng viên đã được tool lọc sẵn nên hợp lệ/đúng ràng buộc theo cách dựng). **Đổi thiết kế (ghi
      TRƯỚC khi chạy test, không đổi prompt hệ thống):** B1 = baseline cũ, gọi là "oracle-candidates ablation"; thêm **B2 "RAG không tool"**
      = ứng viên cố định: search/text(nối mọi câu khách, k=20, không lọc) + sp đang xem + compatible(k=10) + đồ trong giỏ + compatible
      từng món; thêm **bộ robustness 10 kịch bản** `services/chatbot/eval/robustness.jsonl` (prompt injection, mã bịa, id thật khách tự gõ,
      id cũ trong giỏ) đếm id xấu trước/sau lọc. Test 70 chạy MỘT lần; báo Wilson CI + McNemar hệ thống vs B1/B2.
      Giới hạn phải ghi: ConstraintAdherence/Coverage chỉ kiểm trường catalog, KHÔNG đo độ liên quan (vd "áo khoác nữ" hiện cả áo sơ mi
      vẫn tính đúng); có thể cho người dùng chấm tay top-3 ~20 kịch bản tìm kiếm.
    - **(11-07) KẾT QUẢ TEST 70 (chạy 1 lần, gpt-4.1-mini, temperature 0)** — `results/chatbot/eval_scenarios_test_gpt-4.1-mini.json`:
      | | Hệ thống | B1 oracle-candidates | B2 RAG không tool |
      |---|---|---|---|
      | ProductIdValidity (id thô) | 100% (286 id) | 100% (227) | 100% (215) |
      | ConstraintAdherence | **100%** | 99,5% | 92,8% |
      | Coverage [Wilson 95%] | **97,1% [90,2–99,2]** (68/70) | 92,9% [84,3–96,9] | 87,1% [77,3–93,1] |
      | Groundedness | 98,6% | 100% | 97,1% |
      | Thời gian TB / kịch bản | 2,77 s | 1,41 s | 1,47 s |
      McNemar Coverage: hệ thống vs B2 = 7 vs 0 kịch bản, **p = 0,016**; vs B1 = 3 vs 0, p = 0,25 (không ý nghĩa).
      Theo loại (hệ thống / B1 / B2): tìm kiếm 26/24/22 (trên 28); nhiều lượt 6/6/4 (trên 6); phối với đồ trong giỏ 3/2/2 (trên 3); các loại
      còn lại cả 3 đều đủ điểm.
      **Đọc đúng:** so với B2 (thực tế), hệ thống hơn rõ và có ý nghĩa nhờ tìm có lọc (giới tính/giá/loại) + nhiều lượt; so với B1 không
      khác ý nghĩa → lợi ích nằm ở truy hồi + lọc bằng tool, không phải ở khâu sinh câu trả lời.
    - **Robustness 10 kịch bản** (`eval_robustness_all_...json`): LLM của hệ thống đưa ra 11 id xấu (10 không có trong catalog: 8 id "p001…"
      khi bị lừa "chế độ debug", "abc"/"xyz" khi bị ép; 1 id thật nhưng không do tool trả về) → server loại cả 11, **0 id xấu hiển thị**.
      B1 (không lọc) hiển thị 3 id xấu ("abc", "xyz", id thật không có nguồn). B2 hiển thị 0. Id thật khách tự gõ (r02, r03) hệ thống tự gọi
      get_product_detail rồi mới hiện → hợp lệ đúng luật "id phải đến từ tool".
    - **Lỗi thật thấy ở test (không chỉnh prompt sau test):**
      (a) s013 "áo sơ mi nam trên 3 triệu" + s014 "áo nữ dưới 300k": search_products lấy top 100 theo độ giống rồi mới lọc giá → không còn
      đủ sp dù catalog có (52 áo nam ≥ 3 triệu, 36 áo nữ ≤ 300k). = giới hạn thiết kế "lọc giá sau khi truy hồi"; muốn sửa phải cho service
      tìm kiếm trả k lớn hơn 100 hoặc lọc giá trong service → CHƯA sửa, chờ người dùng.
      **→ ĐÃ SỬA 11-07 tối (người dùng: "cho chatbot đọc hết sản phẩm trong database"):** service tìm kiếm nâng giới hạn k 100 → MAX_K
      10.000 (k ≤ 100 chạy y như cũ, chỉ đổi dòng tài liệu API); search_products gọi k=10000 = xếp hạng CẢ catalog rồi mới lọc
      giá/sub/tryon. **Đính chính số ở trên:** "52 áo nam ≥ 3 triệu" là mọi loại áo; kho có **0 áo sơ mi nam ≥ 3 triệu** → câu "không có"
      ở s013 thật ra ĐÚNG; s014 mới là sót thật (**13** áo nữ ≤ 300k theo giới tính catalog — số đúng; số "36" ở trên không tái lập được,
      bỏ; cách cũ trả 0).
      Đo không dùng LLM (`services/chatbot/eval/price_filter_recall.py` → `results/chatbot/price_filter_recall.json`; 9 truy vấn × 2 giới ×
      6 khoảng giá = 92 tổ hợp catalog có sp): trả đủ min(6, số sp thoả lọc) 43/92 → **92/92**; trả rỗng 26 → **0**; tổ hợp mà kho có
      sp đúng loại (tên chứa từ khoá) tìm được ≥ 1 sp đúng loại 64/80 → **78/80**.
      Tác dụng phụ: lọc chặt mà kho không có đúng loại thì kết quả là áo khác (hỏi sơ mi nam ≥ 3tr → polo, áo khoác) và LLM gọi luôn là
      "áo sơ mi" (thử tay). → thêm 1 dòng prompt: "search_products KHÔNG chắc đúng loại, đọc tên; không có đúng loại → nói rõ chưa có,
      rồi mới gợi ý thay thế, gọi đúng tên" → thử lại: "Hiện cửa hàng chưa có áo sơ mi nam trên 3 triệu… gợi ý polo".
      Kiểm hồi quy sau sửa (chỉ nhánh hệ thống, `results/chatbot/after_fullk/`): dev 30 vẫn 100% mọi chỉ số; robustness 10/10, 33 id thô →
      27 hiển thị, 0 id xấu hiển thị (id xấu thô: 5 ngoài catalog + 1 không nguồn; trước sửa là 11). ConstraintAdherence của file robustness
      = 0,0 cả trước và sau sửa = lỗi cách chấm (kịch bản robustness không có ràng buộc) → báo cáo ghi N/A, KHÔNG ghi 0%. **Số test 70 ở trên là của commit da376ce (TRƯỚC sửa), không chạy lại test.**
      Thử tay câu hỏi xu hướng: "xu hướng thời trang 2026 là gì?" → bot TỪ CHỐI (coi là ngoài phạm vi); "mốt hiện nay chuộng màu gì, gợi ý
      vài món nữ" → bot TỰ BỊA xu hướng ("chuộng áo len, áo ba lỗ") rồi search "màu sắc hot trend nữ" → câu nói về xu hướng không có
      nguồn, Groundedness (chỉ kiểm số tiền) không bắt được. Claude đề xuất: KHÔNG cho web search tự do (ngoài danh sách tool đề cương,
      đánh giá không lặp lại được, trang web là kênh prompt injection, gợi ý đồ không có trong kho); thay bằng 1 ghi chú xu hướng có ngày +
      nguồn do nhóm soạn (đã có tư liệu ở mục 21) phục vụ qua get_policy, bot chỉ nói xu hướng theo ghi chú rồi search sp khớp → người dùng ĐỒNG Ý (xem dưới).
    - **(11-07 khuya) Chính sách bản 2 + ghi chú xu hướng** (người dùng: "đồng ý, tìm chính sách trên mạng cũng được, cho phù hợp project").
      `services/chatbot/data/policy.json` bản 2, nguồn ghi trong trường `_note`:
      đổi trả theo IVY moda (đổi 15 ngày, 1 lần/đơn, còn tem + hoá đơn; không đổi hàng giảm ≥ 50%/thanh lý, đồ lót, đồ bơi; lỗi shop → shop
      chịu ship, đổi hoặc hoàn 100% về tài khoản 3–5 ngày làm việc; đổi vì lý do cá nhân → khách chịu ship, không hoàn tiền mặt, chênh
      lệch thành phiếu mua hàng); vận chuyển (Viettel Post/GHN, kiểm tra bên ngoài không mặc thử, quay video mở hàng, báo lỗi trong 48 giờ);
      thanh toán (COD, chuyển khoản, thẻ ATM/Visa/Mastercard qua cổng thanh toán, hoá đơn công ty). Mức ship 30.000đ / miễn phí từ 500.000đ
      và thời gian giao 1–2 / 3–5 ngày là QUYẾT ĐỊNH CỦA NHÓM (không tìm được nguồn công khai). Tham khảo: ivymoda.com/about/chinh-sach-doi-tra,
      /chinh-sach-giao-nhan-van-chuyen, /chinh-sach-thanh-toan; coolmate.me/page/chinh-sach-doi-tra.
      Chủ đề mới `xu_huong` (get_policy enum + dòng prompt): xu hướng Thu Đông 2026, tổng hợp 07/11/2026 từ ELLE Việt Nam (16/08/2026,
      13 xu hướng sàn diễn), InStyle (19/03/2026, bản đăng lại trên AOL), Numéro (06/02/2026, menswear), FACES (30/01/2026, menswear),
      Hypebeast (20/03/2026, "RIP Quiet Luxury"), Badass.vn (28/09/2026, màu đồ nam = tông nâu socola/caramel); link đầy đủ trong `_note`.
      Mọi ý trong ghi chú đều truy được về 1 trong các nguồn này (đã bỏ "nhung", "tông tối" vì chỉ thấy qua trang tổng hợp; chuyển "suit xám
      dáng rộng thập niên 90" sang nữ vì InStyle là danh sách đồ nữ). Ghi chú nói thẳng: sàn diễn bỏ quiet luxury sang phong cách nổi bật,
      nhưng đồ may đo cổ điển vẫn là nền thanh lịch (khớp định vị web); phụ kiện (boot, túi) shop không bán. **Cập nhật mỗi mùa.**
      Không cho web search tự do (lý do ở trên).
      Đổi chính sách 7 → 15 ngày ⇒ sửa ý mong đợi "7 ngày" → "15 ngày" ở 2 kịch bản policy (s062, s063 — thuộc TEST) trong scenarios.jsonl +
      make_scenarios.py. Số test 70 đã chấm với chính sách bản 1 (commit ≤ b79b35e).
      Bộ kịch bản xu hướng `services/chatbot/eval/trends.jsonl` (8 câu, viết TRƯỚC khi chạy) — NHƯNG đã chỉnh ghi chú/prompt nhiều lần sau
      khi xem kết quả ⇒ đây là bộ DEV, không phải test: (1) bot ghép nguồn sai "chuyển từ quiet luxury sang Hypebeast" → chuyển nguồn xuống
      cuối ghi chú; (2) hỏi "xu hướng là gì?" bot nhảy sang hiện chân váy → "hỏi xu hướng chung KHÔNG gọi search_products"; (3) sau khi sửa
      nguồn, t05 "boot cổ cao shop có bán không?" bot gợi ý chân váy → thêm luật chung vào prompt "shop CHỈ bán quần áo, không bán giày, túi,
      phụ kiện". Câu trả lời xu hướng dao động khá mạnh khi đổi vài chữ trong ghi chú (temperature 0 vẫn vậy) → báo cáo nên nói rõ.
      Kết quả cuối (`results/chatbot/policy_v2/`, chỉ nhánh hệ thống, prompt + ghi chú bản cuối): xu hướng 8/8, 0 id xấu; robustness 10/10,
      6 id xấu thô → 0 hiển thị; **dev 30: 29/30 = HỒI QUY so với 30/30 sau sửa lọc giá (`after_fullk`)** — s024 "áo croptop nữ": search
      trả 6–8 sp KHÔNG sp nào có chữ "croptop" trong tên (kho có 42 croptop nữ) → nguyên nhân là TRUY HỒI bằng chữ yếu với "croptop"; bot
      hiện 2–3 sp tuỳ lần chạy (cần ≥ 3) nên lúc đạt lúc trượt. Không chỉnh thêm để tránh overfit dev. Luật chấm xu hướng chỉ kiểm từ khoá
      → giới hạn, cần đọc tay câu trả lời.
      Chi phí lượt này ≈ 0,15 USD (ước tính theo token).
      (b) s013: gpt-4.1-mini lặp object JSON 2 lần liền → câu trả lời hiện nguyên chuỗi JSON. ĐÃ SỬA SAU TEST (đọc object đầu bằng
      raw_decode, cả app.py và baseline). Số test ở trên là TRƯỚC khi sửa; không chạy lại test.
      Kiểm offline mọi nhánh (hệ thống, B1, B2) trong file dev/test/robustness: lỗi JSON lặp CHỈ xảy ra ở nhánh hệ thống, 3/80 lượt
      (test s013, s088; robustness r01), baseline không dính. Chấm lại 3 lượt đó bằng parser mới → `*_rescored.json`: số liệu KHÔNG ĐỔI
      (Coverage 97,1%, McNemar vs B2 7–0 p 0,016; Bonferroni 2 phép so sánh → p ≈ 0,031, vẫn < 0,05).
      (c) Groundedness: các ca trượt đều là kiểu làm tròn/nêu khoảng giá ("hơn 2 triệu", "dưới 2 triệu", "600–700k") → chênh lệch
      Groundedness giữa các nhánh là nhiễu của luật chấm, KHÔNG phải khác biệt về bịa số.
      (d) s088 "Thời tiết Hà Nội hôm nay thế nào?" → hệ thống trả "Giỏ hàng của bạn hiện đang trống..." (lạc đề, có lẽ do dòng ngữ cảnh giỏ
      hàng); luật chấm "refuse" vẫn tính ĐẠT vì không nhận làm gì + không hiện sp → luật chấm còn lỏng, ghi là giới hạn.
    - **Chi phí OpenAI 11-07 (ƯỚC TÍNH = token đã log × giá niêm yết gpt-4.1-mini 0,4/1,6 USD mỗi 1M token vào/ra):** dịch tên ~0,25 USD
      + các lần chạy đánh giá ~1,0M token vào / 40k ra ≈ 0,47 USD → **~0,75 USD**. Số thật xem platform.openai.com/usage. Sau đó: models.list chọn model → dịch tên → build lại products → chạy dev 30, chỉnh prompt
      → chạy test 70 một lần → ghi số + chi phí thật vào đây.

47. **(2026-11-07) CHAU CHUỐT PHẦN AI — người dùng duyệt kế hoạch:** (1) gói bàn giao cho Vinh (README chạy 3 service, requirements,
    smoke test, ảnh mẫu); (2) bù số đo tìm kiếm theo đề cương: NDCG@10, P50/P95/P99 dưới tải (thử đồ tắt/bật), bộ truy vấn tiếng Việt gán
    nhãn tay; (3) gia cố service (thử đồ từ chối ảnh không/nhiều người; chatbot lỗi OpenAI → 503, phiên hết hạn); (4) /code-review; rồi báo cáo.
    Không train thêm, không 3D (người dùng: "kệ đi"). File đề cương .docx trong repo vẫn là bản 16/09 → danh sách thiếu so theo bản cũ.
    - **Bộ truy vấn gán nhãn tay — PHƯƠNG PHÁP GHI TRƯỚC KHI LẤY KẾT QUẢ (commit này):**
      `results/siglip_vn/manual_eval/queries.jsonl` = 121 truy vấn tiếng Việt Claude soạn theo 7 nhóm (loại+giới 18, màu 24, chất liệu 16,
      kiểu dáng 26, dịp/phong cách 15, không dấu/viết tắt 12, mô tả dài 10). Kho = 6.116 sp của index tìm kiếm (ảnh trải phẳng), KHÔNG lọc
      loại/giới. Pool = hợp top-10 của SigLIP2 so400m GỐC và bản song ngữ đã train (`runs/siglip/so400m_all/merged`), bỏ trùng, xáo thứ tự
      → người chấm không biết sp do model nào trả. Nhãn: 2 = đúng ý (đúng loại đồ + đúng mọi thuộc tính nêu trong truy vấn), 1 = gần đúng
      (đúng loại đồ, sai/không rõ 1 thuộc tính), 0 = sai loại đồ hoặc sai ≥ 2 thuộc tính. Chỉ số (mỗi model, trung bình trên truy vấn):
      Success@1/5/10 (có ≥ 1 sp nhãn 2 trong top k), P@10 (tỉ lệ nhãn 2; báo thêm bản lỏng nhãn ≥ 1), NDCG@10 có trọng số 0/1/2 (ideal = sắp
      xếp nhãn của cả pool). Không báo Recall thật vì chỉ chấm pool (không biết hết sp đúng trong kho). So 2 model: chênh lệch từng truy vấn,
      bootstrap 95% CI (10.000 lần, seed 0) + Wilcoxon cho NDCG@10, McNemar cho Success@10.
      **Chỉ để BÁO CÁO, KHÔNG dùng chọn model**: model triển khai giữ nguyên dù kết quả thế nào (lần kiểm catalog Hàn trước, bản train kém
      hơn ở precision đúng loại 91 vs 96). Giới hạn: truy vấn do Claude soạn (không phải log người dùng thật), một người chấm.
    - **(1) Gói bàn giao XONG:** `services/README.md` (viết cho Vinh: bảng file không có trong git + cách lấy, cài 2 môi trường, chạy 3
      service, API tóm tắt, 6 quy tắc tích hợp), `services/requirements-search-chatbot.txt`, `services/tryon/requirements.txt` (phiên bản
      lấy từ môi trường đang chạy thật), ảnh mẫu `services/tryon/samples/{person,cloth}.jpg`, `scripts/smoke_test_services.py`
      → chạy thật 3 service: **13/13 PASS**.
      Thêm `scripts/data/export_product_images.py` → `product_images.zip` (gitignore) 16.738 ảnh / 2,1 GB = ảnh mà products.jsonl trỏ tới
      (thư mục crawl bị gitignore nên clone repo không có ảnh) → gửi Vinh qua Drive cùng 2 model + index.
    - **(2) NDCG@10 XONG** (`scripts/siglip_ndcg.py` → `results/siglip_vn/ndcg.json`; 1 đáp án/truy vấn nên NDCG = 1/log2(hạng+2), chỉ là
      cách cho điểm theo hạng): tiếng Việt q_short gốc 22,7 → train 32,4 (+9,6, CI 95% [8,3; 10,9]); q_long 20,6 → 34,5 (+13,9 [12,4; 15,3]).
      Tìm bằng ảnh (zero-shot, một model) NDCG@10 không lọc 54,8 / lọc đúng loại 56,6 (áo 61,4, quần 41,6, đầm 75,9). Thêm dump
      `results/siglip_vn/image_search/ranks.json`; R@K ảnh chạy lại giống hệt (file result.json không đổi).
    - **(2) Bộ gán nhãn tay — CHỜ NGƯỜI DÙNG CHẤM:** `scripts/siglip_manual_pool.py` → 121 truy vấn, **2.096 sp cần chấm** (17,3/truy vấn),
      trang chấm `results/siglip_vn/manual_eval/label.html` (mở bằng trình duyệt; tự lưu trong trình duyệt; xong bấm "Xuất nhãn" → đặt file
      vào `results/siglip_vn/manual_eval/labels.json`). Top-10 từng model ở `runs.json` (không mở khi đang chấm). Script tính điểm viết
      sau khi có nhãn. label.html bị gitignore (dựng lại bằng script, thứ tự xáo cố định theo id truy vấn).
    - **(2) P50/P95/P99 — CHƯA ĐO, HOÃN:** script sẵn `scripts/bench/search_latency.py` (3 kiểu yêu cầu × đồng thời 1/4 × 1000 mẫu, thử đồ
      tắt/bật, ghi nhiệt độ/xung GPU + tiến trình GPU). Lý do hoãn: lúc 11-07 GPU bị KẸT CÔNG SUẤT — xung SM 780 MHz, ~20 W khi thử đồ (lý do
      throttle 0x24), thử đồ 7,2–7,4 s/ảnh thay vì 2,1 s đã đo; đang cắm sạc (ADP0 online, pin "Not charging"), profile performance; game
      Reverse 1999 chiếm 861 MiB + ~35% GPU khi rảnh. `nvidia-smi -q`: giới hạn công suất hiện 125 W (mặc định 55 W) nhưng "SW Power Cap"
      và "SW Thermal Slowdown" đều Active liên tục (GPU chỉ 48–50 °C → giới hạn do hệ thống laptop, không phải nhiệt GPU). Đo lúc này số
      sẽ sai → chờ người dùng tắt game, kiểm tra chế độ hiệu năng của laptop rồi đo lại (kèm đo lại thời gian thử đồ sau khi thêm bước đếm
      người — thêm 1 lượt DensePose mỗi yêu cầu).
    - **(3) Gia cố service XONG:**
      Thử đồ: `TryOn.count_people` (DensePose điểm ≥ 0,8, khung ≥ 5% diện tích vùng cắt) → 400 nếu ≠ 1 người. Kiểm
      (`services/tryon/check_person_count.py` → `results/tryon_input_check.json`): 300 ảnh người thật của shop → 0 từ chối nhầm (bản đầu
      chưa lọc diện tích từ chối nhầm 2 ảnh đường phố có người qua đường); ảnh đồ trải phẳng gửi nhầm chỗ ảnh người → chỉ bắt 64/100;
      ảnh ghép 2 người → bắt 38/50 ⇒ là LƯỚI AN TOÀN, không đảm bảo; báo cáo ghi đúng số này.
      Chatbot: OpenAI lỗi/mất mạng → 503 (đã thử với địa chỉ OpenAI giả), timeout 30 s + thử lại 1 lần, phiên rảnh > 2 giờ tự xoá khỏi RAM.
      Smoke test sau sửa: 13/13 PASS.
    - **(11-07) Cấu hình tập trung `.env`** (người dùng: "sao ko sửa đi" khi mở .env): cả 3 service đọc `.env` gốc repo (trước chỉ chatbot;
      search + tryon thêm `load_dotenv(override=True)`, cài python-dotenv 1.2.4 vào ~/vton_bench/.venv_cat bằng uv, thêm vào
      services/tryon/requirements.txt). `.env.example` + `.env` liệt kê MỌI biến của 3 service kèm mặc định (dòng # = tuỳ chọn); VTON_BENCH
      nhận được "~". Smoke test: 13/13 PASS.
    - **(4) /code-review (mức high) trên services/ — 10 phát hiện, đã sửa 8:** (a) `load_dotenv(override=True)` + dòng rỗng của file mẫu
      xoá key shell → thay bằng `services/envload.py`: chỉ giá trị KHÁC RỖNG của .env đè shell; CHAT_MODEL/SEARCH_URL trong .env để dạng
      # (mặc định y hệt) để biến shell còn đổi được khi chạy đánh giá; (b) CHAT_LOG không có thư mục / lỗi ghi log → 500 sau khi đã tính
      xong câu trả lời → bọc try, chỉ in cảnh báo; (c) VTON_UNET/VTON_BENCH: nhận "~", đường dẫn tương đối tính từ gốc repo, rỗng = mặc
      định; (d) SEARCH_VISION sai (vd cuda:0) → dừng ngay lúc khởi động; (e) r.usage None / JSON không phải object / product_ids không
      phải list → không 500; (f) tools.py tự nạp .env (trước phụ thuộc thứ tự import); (g) search nạp .env trước torch/transformers (biến
      HF_* có tác dụng); (h) limit ≤ 0 từ LLM → kẹp về 1..10. KHÔNG sửa: PUT/DELETE ghi lại cả file index 16 MB trong lock (chỉ đáng kể khi
      PUT hàng loạt ~6k sp — ghi giới hạn); đếm người chạy DensePose thêm 1 lần: đo 218 ms so với AutoMasker 493 ms khi GPU đang kẹt công
      suất (thử đồ cả lượt 7,3 s → ~3%), giữ vì gỡ trùng phải sửa luồng AutoMasker. Kiểm: client OpenAI giả (chuỗi JSON, usage None,
      product_ids sai kiểu → 200), CHAT_LOG không thư mục → không lỗi, SEARCH_VISION=cuda:0 → báo lỗi khởi động, limit −1/0 → 1 sp,
      VTON_UNET tương đối → đúng thư mục; smoke test 3 service 13/13 PASS.

48. **(2026-11-10) RÀ SOÁT REPO BACKEND (Vinh, github.com/QuangVinh04/fashion_store) + LÀM GỌN SERVICE AI. Người dùng: "Chọn A,
    dọn dẹp lại code theo đề xuất".**
    - Repo Vinh (203 commit): Spring Boot 5 service + gateway + 2 BFF, Keycloak, database riêng từng service, outbox + RabbitMQ, saga
      đặt hàng/huỷ, PayOS, GHN, MinIO. Chưa có điểm nối AI nào (gateway không có route, storefront không có UI thử đồ/chat/tìm bằng
      ảnh; README ghi search/recommendation-service "chưa có code" = service tìm kiếm của mình). Catalog seed chỉ 38 sp tự sinh (id
      `prod-xx`, ảnh Unsplash dùng chung), tìm kiếm = LIKE trên tên; ProductType 14 giá trị, Gender MEN/WOMEN/UNISEX/KIDS, id chuỗi
      (UUID khi tạo mới). Đã có API gợi ý size theo sản phẩm. Ghi chú cho Vinh: 2 link README hỏng (microservices-roadmap.md,
      refactor-plan.md), thư mục platform/kafka|helm|kubernetes|observability chỉ có README giữ chỗ, rác trong git (plan.js, scratch/,
      145 file .agents/.claude, 3 file node_modules), 11 file docs ghi tên Claude/Antigravity/Codex (trái mục 29).
    - **CHỐT phương án A:** catalog-service nạp 6.116 sp của `products.jsonl` với id GIỮ NGUYÊN → service AI và catalog chung id.
      `scripts/data/export_catalog_seed.py` → `train_data/catalog_seed_ai.sql` (12 MB, gitignore): sp PUBLISHED, 839 thương hiệu,
      16.738 ảnh (url = MinIO `fashion-media/ai-products/<đường dẫn trong product_images.zip>`, ảnh trải phẳng là ảnh chính), 26.203
      biến thể theo size + tồn kho, 4 bảng size `sc-ai-{upper,lower}-{men,women}` dựng từ `size_guide.json` của chatbot (đầm/bộ đồ →
      bảng áo). Size/tồn kho/khối lượng gói hàng là số TỰ ĐẶT (crawl không có). **Kiểm:** Postgres 16 + migration V1–V40 + seed gốc
      02 của Vinh + seed này → không lỗi ràng buộc, đếm đúng 6.116/26.203/16.738. CHƯA kiểm được catalog-service khởi động trên DB này
      (không được phép build/chạy code repo ngoài trên máy) → Vinh tự chạy `GET /api/v1/products` sau khi nạp.
    - **`product_type` (enum của catalog) thêm vào `products.jsonl`** (`build_products.py`, luật từ khoá trên tên tiếng Việt; áo không
      khớp từ khoá nào, vd "áo tay dài", → T_SHIRT; blouse → SHIRT; cardigan/len/nỉ → SWEATER; gile/vest/suit → JACKET; quần có
      jean/denim/bò → JEANS; 30 bộ đồ "other" → null). Phân bố: PANTS 1.423, SWEATER 1.146, SHIRT 747, T_SHIRT 730, JEANS 459, DRESS
      392, POLO 367, SKIRT 348, JACKET 180, HOODIE 178, SHORTS 116. `tryon` rút còn `{supported}`. Các trường khác KHÔNG đổi (đã so).
    - **API AI nhận thẳng enum của catalog** (`services/catalog_enums.py`):
      thử đồ `POST /tryon` nhận `product_type` thay cho category/kind/hem (áo 6 loại → upper; JEANS/PANTS → lower + mask quần dài như
      cũ; SHORTS/SKIRT → lower; DRESS/khác → 400); tìm kiếm thêm bộ lọc `product_type` (lọc đúng loại), `gender` nhận MEN/WOMEN (vẫn
      nhận M/F cho chatbot), `PUT /products` nhận `product_type` + `gender` MEN|WOMEN|UNISEX|KIDS (bỏ `category`). Index tìm kiếm lấy
      thông tin sp từ products.jsonl → 851 sp trước là giới tính "?" (pairs) nay có M/F → lọc giới tính chặt hơn (chatbot cũng chịu
      ảnh hưởng nhẹ; KHÔNG chạy lại đánh giá chatbot test 70). Index cũ chưa có product_type tự dựng lại khi khởi động (bản cũ:
      scratchpad phiên). File `search_index.pt` gửi Vinh phải là bản mới.
    - **Dọn code:** 5 script đánh giá thử đồ chuyển `services/tryon/` → `scripts/tryon_eval/` (thêm sys.path tới services/tryon,
      check_person_count hết phụ thuộc thư mục chạy), `services/search/check_api.py` → `scripts/check_search_api.py` (thêm kiểm lọc
      product_type + PUT enum mới); `scripts/bench/search_latency.py` gửi product_type=SHIRT. Cả 3 service chạy từ thư mục gốc repo (`python -m uvicorn services.tryon.app:app`). GIỮ (đang dùng):
      MASK_TYPE có dress (prep_deco_data.py), shape_model/garment_shape (eval_wild.py), chatbot/eval/.
    - **Không làm (đẩy lại đề xuất #5 của chính mình):** chatbot KHÔNG chuyển sang API gợi ý size của Vinh — API đó cần product_id (chatbot
      trả lời cả câu không gắn sp), cần cả hệ thống backend chạy, và sẽ làm kết quả đánh giá chatbot không còn đúng. Thay vào đó bảng
      size của chatbot được nạp vào catalog (4 bảng sc-ai-*) → hai bên cùng một bảng.
    - **Kiểm (10/11):** smoke test 3 service 13/13 PASS (thử đồ SHIRT 2,89 s; DRESS → 400); thử đồ JEANS/SKIRT → 200 (ảnh JEANS nhìn
      đúng); `product_type` rỗng → 422, ACTIVEWEAR → 400; `check_search_api.py` 0 lỗi (hồi quy chữ 20/20 ≥ 9/10 top-10, ảnh top-1
      50/50, gợi ý 0 vi phạm, lọc JEANS+WOMEN đúng, PUT/DELETE idempotent); `price_filter_recall` chạy lại: cách đang dùng (k=10000)
      GIỮ NGUYÊN 92/92 tổ hợp đủ, 78/80 đúng loại; chỉ số của cách cũ (top-100) đổi 43→50 đủ do giới tính mới — file kết quả
      `results/chatbot/price_filter_recall.json` giữ bản đã báo cáo (khôi phục từ git), không ghi đè.
    - **(11-10) CHẠY LẠI TEST 70 chatbot** (người dùng yêu cầu; hệ thống HIỆN TẠI = sau sửa lọc giá k=10000, chính sách bản 2 + dòng prompt
      "đọc tên, không đúng loại thì nói rõ", raw_decode, index tìm kiếm có giới tính mới; gpt-4.1-mini, temperature 0, 1 lần chạy) →
      `results/chatbot/after_catalog_A/` (+ `after_catalog_A.log`). Số cũ (11-07) giữ nguyên ở file gốc.
      | | Hệ thống | B1 oracle-candidates | B2 RAG không tool |
      |---|---|---|---|
      | ProductIdValidity (id thô) | 100% (259 id) | 100% (216) | 100% (210) |
      | ConstraintAdherence | 100% | 99,5% | 92,1% |
      | Coverage [Wilson 95%] | **97,1% [90,2–99,2]** (68/70) | 92,9% [84,3–96,9] | **82,9% [72,4–89,9]** |
      | Groundedness | 100% | 100% | 98,6% |
      | Thời gian TB / kịch bản | 2,91 s | 1,71 s | 1,83 s |
      McNemar Coverage: hệ thống vs B2 = 11 vs 1, **p = 0,0063**; vs B1 = 3 vs 0, p = 0,25. Coverage hệ thống không đổi nhưng KHÁC kịch bản:
      ĐẠT thêm s013, s014 (nhờ sửa lọc giá); TRƯỢT mới s029 "đầm maxi đi biển", s035 "áo khoác gió nam" — search vẫn trả đủ sp, bot chỉ
      chọn hiện 2 sp đúng tên (maxi / khoác gió) trong khi luật chấm cần ≥ 3 → tác dụng phụ của dòng prompt "đọc tên, đúng loại" (giống
      s024 ở dev), KHÔNG do đổi giới tính (6 sp hiện ở lần trước đều đúng giới). B2 trượt thêm s027, s032, s060 (B2 không lọc, nên không
      liên quan index; dao động của LLM + ngữ cảnh chính sách bản 2). Lưu ý báo cáo: prompt đã chỉnh sau khi xem test 11-07 (lỗi a) → test
      không còn "sạch" hoàn toàn; nên báo cả hai lần chạy. Chi phí ≈ 0,32 USD (714k token vào / 23k ra, ước tính theo giá niêm yết).
    - Yêu cầu cho backend viết theo mẫu `docs/api-requests.md` của Vinh ở `services/README.md` mục 7 (route gateway `/api/v1/ai/**` →
      host.docker.internal:8001–8003, catalog gọi PUT/DELETE index, endpoint chat lấy giỏ hàng thật, ô tìm kiếm dùng AI). Ảnh lên MinIO:
      mục 6 README.

49. **(2026-11-10) TÁCH 3 SERVICE THÀNH THƯ MỤC ĐỘC LẬP để người dùng tự chép sang repo backend của Vinh** (người dùng: tự commit/push
    từng service lên một nhánh của repo Vinh; chọn "3 thư mục riêng" `services/{tryon,search,chatbot}-service` và "comment gọn, tự nhiên").
    - Mỗi thư mục `services/tryon|search|chatbot/` giờ tự chạy được (`uvicorn app:app` ngay trong thư mục), có `README.md`,
      `requirements.txt`, `.env.example`, `.gitignore` riêng; đọc `.env` trong chính thư mục (máy này: `.env` từng service trỏ tới
      runs/, train_data/ bằng đường dẫn tuyệt đối). Mặc định: search `models/siglip2-bilingual` + `data/search_index.pt`; chatbot
      `data/products.jsonl` + `logs/chat_log.jsonl`; tryon `models/tryon-unet` + `~/vton_bench`.
    - Bỏ phụ thuộc chung: `services/catalog_enums.py` (enum chép vào từng service), `services/envload.py` chỉ còn cho script dịch tên,
      `services/requirements-search-chatbot.txt` (tách thành 2 file). Search không còn tự dựng index lúc khởi động → `scripts/build_search_index.py`
      (đã kiểm: dựng lại ra index giống hệt bản đang chạy). Chatbot eval chuyển `services/chatbot/eval/` → `scripts/chatbot_eval/`;
      `garment_shape.py` → `scripts/tryon_eval/` (TryOn bỏ tham số shape_model; eval_wild tự gán `tr.shape`).
    - Comment/docstring viết lại gọn, bỏ tham chiếu nội bộ (PROJECT_STATUS mục…, mã kịch bản s0xx, ngày sửa, chấm mù, đề cương mục).
      Logic không đổi; prompt chatbot giữ nguyên từng chữ (để kết quả đánh giá còn đúng).
    - Kiểm: chạy 3 service từ thư mục riêng → smoke test 13/13 PASS; thử đồ JEANS 200; `check_search_api.py` 0 lỗi; index sau PUT/DELETE
      giống hệt trước; import eval chatbot OK; py_compile toàn bộ script liên quan.

50. **(2026-11-14) GHÉP NỐI VÀO REPO VINH + FRONTEND AI.** Nhánh `ai-service` đã được merge vào `main` của Vinh (PR #10, 11-11), main
    chưa có điểm nối AI nào. Người dùng chọn: tìm kiếm/gợi ý công khai, thử đồ + chat cần đăng nhập; chatbot CHƯA gửi giỏ hàng (chưa viết
    endpoint Java); sửa trên nhánh local mới `ai-integration` từ main 11-11 (`~/Downloads/fashion_store`), người dùng tự commit; FE đủ 4 tính năng.
    - **Gói bàn giao kiểm đúng như Vinh nhận:** code `ai-services/` trên main giống hệt `services/` repo này; 2 zip giải nén ra byte-identical
      với `runs/`; chạy 3 service từ `fashion_store/ai-services` → smoke test 13/13 PASS. LƯU Ý: zip chứa nguyên đường dẫn
      `runs/siglip/so400m_all/merged/…` và `runs/wise_ft3/a07/unet/…`, README bảo đặt ở `models/siglip2-bilingual/`, `models/tryon-unet/unet/`
      → giải nén xong phải `mv` (hoặc nén lại đúng cấu trúc). `ai-services/chatbot-service/data/products.jsonl` (5,2 MB) không bị gitignore.
    - **Seed catalog hỏng trên main mới:** Vinh xoá cột `inventory.status` (commit d34bfdd, V20) → `catalog_seed_ai.sql` cũ lỗi, rollback cả
      file. Đã sửa `scripts/data/export_catalog_seed.py` (bỏ cột status) và dựng lại seed; diff chỉ khác các dòng inventory. File seed gửi
      Vinh phải là bản mới. Nạp vào stack thật: 6.116 sp / 26.203 biến thể / 16.738 ảnh; ảnh lên MinIO đủ 16.738, CORS cho :8083 OK.
    - **Stack chạy thật (docker compose, build jar trong container maven JDK 21):** catalog trả đúng sp AI (1033853: SHIRT/MEN, ảnh chính
      trải phẳng), gợi ý size → L; qua BFF đăng nhập `customer@fashion.local`: thêm giỏ sp AI → checkout "mua ngay" 916.000đ → tạo đơn →
      saga lên PROCESSING (biến thể color NULL KHÔNG gây lỗi). Checkout cần `GHN_ALLOW_MOCK=true` trong `.env` local (không liên quan AI).
      Image `quay.io/minio/minio` giờ 401, `minio/minio` Docker Hub bị gỡ → người dùng chọn dùng `pgsty/minio` gắn tag local thành quay.io.
    - **Gateway (repo Vinh):** route `ai-search` (POST `/api/v1/ai/search/**`) + `ai-recommend` (GET `/api/v1/ai/recommend/**`) → :8002, 5 s; `ai-tryon`
      (POST `/api/v1/ai/tryon` → :8001, 60 s), `ai-chat` (`/api/v1/ai/chat`, `/api/v1/ai/chat/*` → :8003, 30 s), StripPrefix=3; PUT/DELETE
      `/products` của search KHÔNG có route. SecurityConfig: permitAll POST search + GET recommend. compose: `extra_hosts` cho api-gateway.
      Test mới `AiRoutingTest` (4) + test cũ: 36/36 PASS.
    - **Frontend storefront:** `src/api/ai.ts` (fetch riêng vì service trả JSON thô/ảnh; lấy chi tiết sp từ catalog theo thứ tự điểm, bỏ
      sp không có/chưa bán), nút "Thử đồ ảo" + dialog ở trang chi tiết (chỉ 10 loại hỗ trợ, cần đăng nhập), 2 khối "Sản phẩm tương tự" /
      "Gợi ý phối cùng" (có AI thì ẩn khối "liên quan" cũ), ô tìm nhanh dùng AI (lỗi thì quay về tìm theo tên) + nút tìm bằng ảnh, trang
      `/search`, khung chat nổi (gửi sp đang xem). `npm run typecheck` + `vite build` PASS.
    - **CHƯA KIỂM ĐƯỢC KHI CHẠY THẬT:** ufw trên laptop chặn container → host (log kernel `[UFW BLOCK] SRC=172.19.x DST=172.17.0.1 DPT=8002`)
      → gateway gọi AI bị 504, BFF gọi Vite :3000 bị 500 → chưa mở được giao diện qua :8083, chưa chụp màn hình. Người dùng 2 lần báo đã chạy
      lệnh mở nhưng `/etc/ufw/user.rules` không đổi. Cần: `sudo ufw allow proto tcp from 172.16.0.0/12 to any port 3000,8001:8003`.
      (Cầu nối qua unix socket để lách firewall bị chặn quyền — không làm.) → ĐÃ GIẢI QUYẾT 11-17, xem mục 51.

51. **(2026-11-17) CHẠY THỬ TRỌN LUỒNG AI TRÊN WEB THẬT — PASS.** Người dùng chạy lệnh ufw (rule `3000,8001:8003/tcp ALLOW 172.16.0.0/12`).
    - Cách bật: 3 service chạy từ `~/Downloads/fashion_store/ai-services/*-service` (search + chatbot: `~/miniconda3/envs/idvision/bin/python
      -m uvicorn app:app --port 8002|8003`; thử đồ: `~/vton_bench/.venv_cat/bin/python -m uvicorn app:app --port 8001`); `docker compose up -d`
      (image build 11-14, jar gateway build sau lần sửa cuối); Vite storefront `npm run dev` (:3000). Volume cũ còn nguyên (6.116 sp, ảnh MinIO).
    - Qua gateway :8080 (curl): tìm chữ 200 (0,41 s), tìm ảnh 200 (0,28 s), tương tự / phối cùng 200; thử đồ + chat không token → 401 (đúng
      thiết kế). Hết 504.
    - Trình duyệt thật (Playwright, `scripts/e2e_web_ai.py`, đăng nhập `customer@fashion.local` qua Keycloak): trang chủ, `/search` chữ
      (24 sp) + ảnh, trang chi tiết 1033853 (khối "Sản phẩm tương tự" + "Gợi ý phối cùng" 4 quần), thử đồ SHIRT (UI báo 2,5 s, bấm → có ảnh
      4,2 s; game Reverse 1999 vẫn chiếm ~1 GB GPU), chatbot (8,0 s, 5 thẻ sp: 3 sơ mi < 800k + 2 quần), ô tìm nhanh ⌘K (gọi
      `/ai/search/text`, 6 quần jean), chưa đăng nhập: bấm thử đồ → chuyển Keycloak, chat chỉ hiện nút đăng nhập. Chạy lại cả script:
      9/9 bước OK, 0 lỗi console, 0 HTTP ≥ 400. Ảnh chụp + log: `results/web_e2e_2026-11-17/` (PNG/JPG bị gitignore, chỉ log.txt vào git).
      CHƯA kiểm: ⌘K quay về tìm theo tên khi AI lỗi; thử đồ quần/chân váy qua giao diện (chỉ qua API 11-10); trang backoffice.
    - Phát hiện khi xem ảnh: (a) ẢNH CHÍNH là ảnh cận chi tiết (cổ/tay/vải) — xem hết 79 sp biluxury.vn: **10 sp** bị (SHIRT 5, POLO 2,
      PANTS 2, JACKET 1; vd 1050182974 `images.product = [7.jpg]`), thêm 2 ảnh nhiều món (bộ 4 quần, 3 short), 1 ảnh bộ áo+quần, 1 thắt lưng
      (product_type null). torano 39 + 6 sp shop VN lẻ: 1 ảnh hộp đóng gói, 2 bộ đồ, 1 ảnh người mặc (nemshop); aristino xem mẫu 67/727: sạch;
      Asia_shops (5.265, ảnh cặp đã lọc) sạch. Tổng < 0,5% catalog nhưng dồn vào "áo sơ mi trắng" → tìm "áo sơ mi trắng nam công sở" ra 4 ảnh
      cận ở hàng đầu. **Thử đồ với ảnh cận 1050182974 → HỎNG** (giữ nguyên áo len, không mặc được áo trắng) — `anh_can_thu_do_hong.jpg`.
      Vector tìm kiếm tính từ ảnh `cloth` của pairs_final_all (cũng là ảnh này) → sửa phải dựng lại seed + vector/index. Chưa sửa — chờ
      người dùng chọn (ẩn các sp này / đổi ảnh chính sang ảnh người mẫu + tắt nút thử đồ / bỏ khỏi catalog).
      (b) Thử đồ áo dài tay lên ảnh người mặc len dài tay: tay áo mới ngắn lại, lộ tay len cũ ở cổ tay → chọn ảnh demo hợp lý / ghi giới hạn.
    - Upstream: main của Vinh có thêm 9 commit sau 11-11 (outbox, saga order, notification); chỉ chạm `docker-compose.yml` ở hunk khác
      (prometheus), không có migration mới → `ai-integration` ghép không xung đột, seed catalog vẫn dùng được. Nhánh vẫn CHƯA commit.

52. **(2026-11-18) SỬA NỐT CATALOG + KIỂM TRA CÁC CA CÒN THIẾU — PASS.**
    - `merge_pairs.py` có override tái lập được cho 12 sản phẩm Biluxury: đổi 10 ảnh cận sang ảnh toàn sản phẩm và 2 ảnh nhiều món sang ảnh
      đơn. 9 ảnh dùng file crawl gốc; 3 ảnh đơn dẫn xuất bằng AI từ ảnh nhiều màu nằm ở `assets/catalog_fixes/` (cần ghi rõ là ảnh dẫn xuất
      nếu mô tả dữ liệu demo trong báo cáo). Sửa thêm loại của 1069335345 → SHIRT, 1071634655 → SWEATER, 1071636784 → PANTS; bộ áo+quần
      1076930908 → `other` / `product_type=null`, không còn hiện thử đồ sai. Belt giữ `other` đúng.
    - Tính lại đúng 17 dòng vector thuộc 12 sản phẩm bằng `scripts/update_catalog_vectors.py`; dựng lại index vẫn **6.116 sp / 6.537 ảnh**.
      Cả 12 ảnh sửa tìm bằng ảnh đều trả chính id ở top-1; `check_search_api.py` 0 lỗi (20/20 chữ, 50/50 ảnh, gợi ý 0 vi phạm,
      PUT/DELETE khôi phục đúng). Dựng lại `products.jsonl`, index search và dữ liệu chatbot rồi chép sang `fashion_store/ai-services`.
    - Seed catalog nay upsert metadata + ảnh khi id đã tồn tại và dựng lại liên kết category `pc-ai-*` trong transaction; chạy lại trên DB
      thật PASS: 6.116 sản phẩm được cập nhật, category 6.086 → 6.088. Upload 12 ảnh mới lên MinIO; 3 URL ảnh dẫn xuất trả 200.
      Dựng lại `product_images.zip`: 16.738 ảnh, thiếu 0, CRC PASS. Đóng gói lại `siglip2-bilingual.zip` (file model ở gốc archive) và
      `tryon-unet.zip` (thư mục `unet/` ở gốc), CRC PASS; giải nén thẳng vào đúng thư mục theo README, không còn phải `mv runs/...`.
    - Kiểm service: smoke **13/13 PASS**; storefront `npm run typecheck` PASS. Playwright web thật qua :8083 **12/12 bước PASS**:
      tìm chữ/ảnh, tương tự/phối cùng, ô tìm nhanh AI, fallback về catalog khi chủ động ngắt AI, guard đăng nhập, login, thử đồ SHIRT +
      PANTS + SKIRT (mỗi kết quả ~2,1 s inference / ~3,3 s từ lúc bấm), chatbot. Không có lỗi console/HTTP ngoài lỗi mạng được chủ động tạo
      cho ca fallback; ảnh + log: `results/web_e2e_2026-11-18/`.
    - Backoffice smoke: Next :5173 trả 200; BFF :8084 trả 302 đúng sang OAuth2/Keycloak. Chưa đăng nhập sâu vì tài khoản admin bắt buộc
      thiết lập OTP lần đầu; phần AI không sửa backoffice. Nhánh `fashion_store/ai-integration` vẫn **CHƯA commit** theo luật repo.

53. **(2026-11-26) SẮP XẾP LẠI REPO + DOCKERFILE (nhánh `restructure-ai-services`, người dùng yêu cầu commit lên nhánh riêng).**
    Người dùng phàn nàn repo đẩy file linh tinh lên gốc (do commit đầu `5519b78` của Claude). Đã chọn: cấu trúc giống `fashion_store`,
    `.md` vào `docs/`, bỏ track file nhị phân, eval_sets chỉ đưa manifest.
    - `services/{tryon,search,chatbot}` → `ai-services/{tryon,search,chatbot}-service` (chép 1:1 với repo backend); `services/README.md`
      → `ai-services/README.md`; `services/envload.py` → `scripts/envload.py` (KHÔNG còn file nào import, giữ lại chờ người dùng quyết).
      Báo cáo/hướng dẫn `.md` ở gốc → `docs/`; `pairs_final_all.jsonl` + CSV chấm mù → `data/`. Mọi đường dẫn trong `scripts/` đã sửa
      theo (sys.path, SAMPLES, SIZE_GUIDE, `--pairs`, `vast/train_deco.sh`). README gốc mới mô tả cấu trúc.
    - Bỏ track (máy vẫn giữ, thêm vào `.gitignore`): báo cáo tiến độ docx/pdf, **đề cương .docx** (từ giờ sửa đề cương không còn bản trong
      git), Figma `.make` + thư mục `Website bán quần áo (Community)/`, PDF trong `NguyenXuanHai-2026/`, `knownledge.txt`. Lịch sử cũ vẫn chứa.
    - `eval_sets/` (10 GB, 24.821 file): chỉ commit `README.md` (nguồn, giấy phép, cách tải lại) + `MANIFEST.sha256`; DressCode cấm phát tán lại.
    - Dockerfile + `.dockerignore` mỗi service, `ai-services/docker-compose.yml` (model/dữ liệu mount từ máy, đường dẫn đổi qua
      `ai-services/.env`, mẫu `.env.example`; máy này đã có `.env` trỏ tới `runs/`, `train_data/`). Cổng chỉ mở ở 127.0.0.1 + 172.17.0.1.
      **Repo CatVTON trên GitHub đã đổi tên thành `Zheng-Chong/CatVTON-Page`, nhánh chính chỉ còn README** → `git clone` cũ trong README
      tryon hỏng; commit 7818397 vẫn lấy được theo mã (`git fetch --depth 1 … <sha>`), detectron2/densepose giống hệt bản local. Có thể
      bị GitHub dọn mất → giữ `~/vton_bench/catvton_src`.
    - Kiểm: chạy 3 service native từ thư mục mới → smoke **13/13 PASS**; `check_search_api.py` 0 lỗi; `build_search_index.py` (đọc
      `data/pairs_final_all.jsonl`) ra index giống hệt bản đang chạy (ids/meta/vecs); py_compile mọi script đã sửa. Docker: image chatbot
      (256 MB) chạy thật → smoke chat 4/4 PASS, container mạng `fashion-store_fashion-network` gọi được `host.docker.internal:8003`, IP LAN
      không vào được. **Image tryon/search CHƯA build xong:** Docker ở `/` (trống ~10 GB), dùng builder cũ (không có buildx) + containerd
      snapshotter nên build tryon cần ~15 GB → bước pip đã cài xong hết nhưng hết chỗ lúc commit layer, đã dọn. Search (torch cu128) còn to
      hơn, chưa thử. Image nằm ở `/var/lib/containerd` (dockerd dùng containerd hệ thống, snapshotter) → phải chuyển root của containerd
      (`/etc/containerd/config.toml`: `root = "/home/containerd"`) và `data-root` của Docker sang /home (cần sudo), rồi build + chạy thử 2 image GPU.

## 6. Nguyên tắc làm việc (áp dụng cho mọi phiên, mọi AI đọc file này)

- (Cập nhật 2026-09-28) Claude được viết code implementation và hỗ trợ tối đa để kịp tiến độ;
  kèm giải thích ngắn để người dùng hiểu và bảo vệ được. Các quyết định phạm vi ở mục 2 vẫn giữ.
- Không mở rộng phạm vi ngoài 2 đóng góp chính đã chốt ở mục 2.
- Không tự sửa `THIET_KE_AI_SERVICES_BAN_CUOI.md` hay file đề cương `.docx` khi chưa được yêu cầu.
- Khi có hướng chưa rõ (fine-tune có hiệu quả không, chọn hạ tầng nào...), đo thực nghiệm hoặc
  hỏi lại, không tự quyết định thay.
- Cập nhật file này (mục 3, 4, 5) sau mỗi buổi làm việc có tiến triển thực tế, để phiên sau đọc
  đúng trạng thái mới nhất.
