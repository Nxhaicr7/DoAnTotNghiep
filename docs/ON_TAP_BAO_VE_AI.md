# Ôn tập bảo vệ — phần AI

> **RIÊNG TƯ — không commit, không nộp.** File này liệt kê điểm yếu của đồ án để ôn; xếp cùng loại với `PROJECT_STATUS.md`.

Tài liệu ôn riêng (không nộp). Số liệu lấy từ `PROJECT_STATUS.md` và file kết quả trong `results/`. Phần A là toàn bộ việc kỹ thuật
đã làm; phần B là câu hội đồng hay hỏi kèm ý trả lời; phần C là các "bẫy" không được nói quá.

---

## PHẦN A — Toàn bộ việc kỹ thuật đã làm

### A1. Khảo sát và baseline ban đầu (tuần 1)
- **Thuê GPU Vast.ai** (Linux, SSH). Loại EzyCloudX (Windows, xoá dữ liệu mỗi phiên), Clore.ai (chỉ crypto), Colab/Kaggle T4 16 GB (không đủ).
- **Baseline IDM-VTON và CatVTON trên VITON-HD** (2.032 cặp test, paired): đo SSIM, LPIPS, VRAM, giây/ảnh (`scripts/vast/run_eval.sh`,
  `compute_metrics.py`). IDM-VTON cần **16,4 GB VRAM**, ~4,5 s/ảnh trên H100.
- **Decision gate** (`ft_probe.py`): train thử 20 bước 3 cách (chỉ up-block / LoRA r8 / toàn UNet) để đo VRAM và USD/epoch trước khi
  tốn tiền thật. LoRA r8 batch 4 = 33 GB.
- Viết sẵn pipeline LoRA cho IDM-VTON — **sau đó bỏ** vì IDM không chạy được trên 8 GB.

### A2. Gom dữ liệu mở
- **Tải một phần file zip trên mạng bằng HTTP Range** (`remote_zip.py`, `get_zip_subset.py`): lấy DressCode 12 GB thay vì tải cả 74 GB.
- Glance (ảnh AI sinh), **DeepFashion2** (tự ghép cặp ảnh đồ + ảnh người mặc chính diện), Canifa (HF + crawl sitemap).
- Bộ **chỉ để đánh giá**: Tstars-VTON (ảnh đời thường Taobao) và VTONQA — không bao giờ dùng để train.

### A3. Chọn mô hình thử đồ
1. **So sánh 3 model** IDM-VTON / CatVTON / FastFit trên 300 cặp DressCode (SSIM/LPIPS/FID) + 150 ảnh đời thường.
2. Chốt ràng buộc **chạy trên laptop RTX 4060 8 GB** → khảo sát lại model 2025–2026 (`docs/KHAO_SAT_MODEL_VTON_2026-10.md`).
3. **Chấm mù v2** (150 ảnh đời thường, 3 lượt chấm độc lập, tiêu chí "dùng được / không"):
   DeCo-VTON **72%** · FastFit 43% · CatVTON 19% · Mobile-VTON 12% → **chọn DeCo-VTON 512×384, 10 bước, CFG 2,5**.

### A4. Crawl dữ liệu shop thời trang châu Á
| Nguồn | Cách lấy |
|---|---|
| Musinsa (Hàn) | API danh sách công khai + đọc trang chi tiết lấy ảnh 1024 px |
| 29CM (Hàn, nữ, quiet luxury) | API `display-bff-api` (danh sách) + `bff-api/product-detail` (ảnh); 40.591 sp sau 3 đợt |
| Aristino, Biluxury, Torano, NEM, Dottie, Marc, Chicland (VN) | Nền tảng Haravan/Shopify: endpoint `/collections/all/products.json` phân trang |
| 16 shop VN khác (cho SigLIP2) | Cùng `crawl_haravan.py`, ≤ 3 ảnh/sp → 15.747 ảnh |
- Thăm dò site trước khi crawl bằng trình duyệt tự động (Playwright, `probe_sites.py`) để xem có ảnh trải phẳng, người mẫu châu Á không.
- Chạy lại thì bỏ qua phần đã tải (resume).

### A5. Phân loại ảnh và ghép cặp (`classify_worn_flat.py`)
Mỗi sản phẩm có nhiều ảnh lẫn lộn. Phải tự tách:
- **Ảnh người mặc**: Keypoint R-CNN (17 khớp COCO), điểm > 0,9, thấy đủ khớp theo loại đồ (áo: vai+hông; quần: hông+gối), **quay mặt trước**.
- **Ảnh đồ trải phẳng / cận chi tiết / nhiều món**: tách nền theo màu viền ảnh; vùng đồ chạm ≥ 2 cạnh → ảnh cận; nhiều mảng rời → nhiều món.
- **Ghép cặp**: mỗi ảnh người chọn ảnh đồ có **màu trung bình gần nhất** với vùng giữa người (để khớp đúng biến thể màu).

### A6. Lọc dữ liệu (lần 1 = phân loại/ghép cặp ở A5; các lần sau ở bảng dưới; lý do mỗi lớp đều từ kiểm mắt mẫu ngẫu nhiên)
| Lần lọc | Công cụ | Bắt lỗi gì | Kết quả đợt đầu |
|---|---|---|---|
| 2 | Keypoint R-CNN (`filter_pairs.py`) | ảnh "đồ" thực ra là người bị cắt đầu, ảnh 2 người, ảnh cận, ảnh nhỏ | 5.184 → 4.609 |
| 3 | **SigLIP zero-shot** (`apply_siglip_filter.py`) | ảnh nhiều món, cận vải, "người" không phải người, trang chữ hướng dẫn giặt | 4.609 → 4.386 |
| bổ sung (ft2) | DensePose + SCHP (`body_coverage.py`) | áo cộc mà tay bị che (mặc lớp trong), đo da lộ ở tay/chân | dùng chọn lọc |
- Ngưỡng chọn bằng cách xem top-40 mỗi loại, không đặt bừa. Bản luật đầu từng loại nhầm 13/18 ca → chỉnh lại.
- **Tách chân váy khỏi đầm** (nhóm "dress_skirt" bị gộp → chân váy bị mask cả người).
- **Cân bằng** (`select_balanced.py`): nam:nữ, giới hạn Aristino ≤ 1/3 phần nam (ảnh na ná nhau), bỏ đồ truyền thống.
- Bộ train cuối: **5.919 cặp** (áo 2.747, quần/chân váy/short 2.510, đầm 662). Lỗi còn lại ước ~6% (kiểm 48 cặp ngẫu nhiên).
- **Giữ riêng 137 sản phẩm chưa train** cho chấm mù cuối (chống rò rỉ).

### A7. Fine-tune DeCo-VTON
- Tác giả **không phát hành code train** → tự viết `train_deco.py` theo paper: đầu vào 9 kênh, nửa ảnh đồ thêm nhiễu cùng t, **loss chỉ
  tính trên nửa ảnh người**, DREAM λ=10, bỏ ảnh đồ 10% (để dùng được CFG), AdamW lr 1e-5, bf16. Đã đối chiếu từng dòng với paper và pipeline
  suy luận chính thức (`check_forward.py`: forward khớp cách checkpoint được train).
- Tiền xử lý train **giống hệt service** (`prep_deco_data.py`) để không lệch giữa train và chạy thật.
- Các lần train (full UNet 860M, 2.000 bước × batch 32, GPU thuê ≥ 24 GB):
| Lần | Thay đổi | Kết quả |
|---|---|---|
| ft1 | 5.465 cặp crawl | thắng ở quần/đầm đổi dáng, thua ở áo (giữ tay dài cũ) |
| ft2 | thêm đầm, lọc thêm | ngang ft1, vẫn lỗi quần |
| ft2_aug0 (ablation) | tắt tăng cường mask theo dáng | **giống hệt ft2** → kết quả âm, ghi báo cáo |
| ft3 | trộn **~25% DressCode** mỗi batch | xoá gần hết phần "quên" |
- **Phân tích nguyên nhân gốc** (đáng nói khi bảo vệ): train theo cặp (đồ cũ = đồ mới) nên model **không học được đổi độ dài** (short → quần dài,
  quần dài → váy). Không phải lỗi code.
- **WiSE-FT** (`merge_wise.py`): W = W_gốc + α·(W_ft − W_gốc), α = 0,7 → giữ cái học được, bớt quên. Không tốn GPU.
- **Cổng tự động** thay cho chấm tay mỗi lần: `gate_metrics.py` (đếm ca còn tay dài khi thử áo cộc, ca thử quần ra chân trần) + DressCode-300.
- Model triển khai: **`runs/wise_ft3/a07`** (DressCode-300 tốt hơn GỐC ở cả 3 loại; cổng 0/21 và 0/14).

### A8. Chấm mù cuối
- 142 mẫu ảnh MỚI (sản phẩm giữ riêng + người Tstars), luật chọn tự động đặt TRƯỚC khi sinh ảnh.
- Mỗi mẫu: GỐC vs ft3_a07, thứ tự A/B ngẫu nhiên, khoá giải mã giữ riêng; 3 người chấm; "dùng được" = ≥ 2/3 người.
- Thống kê: khoảng tin cậy **Wilson 95%**, kiểm định **McNemar chính xác** (so cặp trên cùng mẫu).
- Kết quả: tổng 63% → **68%** (p = 0,18); áo 69% → **79%** (p = 0,062); đầm 52% → 52% → **bỏ đầm khỏi phạm vi**.

### A9. Service thử đồ (cổng 8001)
- 4 bước: cắt 3:4 → mask (AutoMasker = DensePose + SCHP) → DeCo sinh ảnh → **dán lại vùng mask lên ảnh gốc** (mặt/nền giữ nguyên).
- **Mask theo dáng quần dài** cho PANTS/JEANS (sửa ca người mặc short thử quần dài).
- **Đếm người** (DensePose) → 400 nếu ≠ 1 người. Lưới an toàn: bắt 38/50 ảnh ghép 2 người, 0/300 từ chối nhầm.
- Chỉ nhận 10 `product_type` của catalog; đầm → 400.
- **~2,1 s/ảnh**, VRAM ~4,3 GB. Sửa lỗi GPU laptop bị kẹt 780 MHz (restart `nvidia-powerd` + cắm lại sạc).

### A10. Tìm kiếm SigLIP2 song ngữ (đóng góp thứ hai)
- **Tự dựng bộ đánh giá tiếng Việt** 2.476 sp từ 7 shop VN (truy vấn ngắn = tên, dài = tên + mô tả), không dùng để train.
- Zero-shot 3 kích cỡ (base / large / so400m) → so400m tốt nhất. Thử **dịch truy vấn Việt → Anh** (VinAI) → q_short GIẢM → không phải lời giải.
- Dữ liệu train: **H&M** (~16k ảnh, câu Anh + câu Việt sinh theo mẫu thuộc tính + mô tả dịch máy) + **16 shop VN** (~15,7k ảnh; khác shop với bộ đánh giá).
- Cách train (`siglip_text_lora.py`, chạy local 8 GB, ~30–60 phút): **khoá phần ảnh** (cache vector ảnh), **LoRA r16 phần chữ**, sigmoid loss,
  gradient checkpointing; chọn epoch bằng shop val riêng (degrey.vn).
- Kết quả R@10 tiếng Việt: q_short **38,0 → 49,9**, q_long **33,5 → 53,7**; McNemar p < 0,0001. Tiếng Anh H&M 86 → 94.
- **Ablation**: mức tăng tiếng Việt đến gần hết từ **ảnh + tên thật của shop VN**, không phải từ câu Việt dịch cho H&M.
- Bộ **gán nhãn tay** 121 truy vấn (pool top-10 hai model, xáo thứ tự, người chấm không biết model): Success@1 56,2 → **74,4**;
  P@10 58,4 → **68,3** (tự tính lại từ `labels.json` + `runs.json`; đối chiếu với bảng trong báo cáo trước khi dùng, nếu lệch thì theo cách tính trong báo cáo).
- **Quy tắc mã hoá bắt buộc**: chữ thường, pad cố định 64 token (sai là tụt độ chính xác mà không báo lỗi).

### A11. Service tìm kiếm + gợi ý (cổng 8002)
- Vector ảnh 6.537 ảnh (6.116 sp) tính trước, **giữ trong RAM/GPU** (~30 MB), lưu file `search_index.pt`; nhân ma trận < 10 ms.
- API: tìm chữ, tìm ảnh, tương tự, phối kèm, PUT/DELETE sản phẩm (idempotent). Lọc theo `product_type`, giới tính.
- Tương tự = cùng loại + giới tính, bỏ bản khác màu. Phối kèm = áo ↔ quần/chân váy, cosine ảnh (**baseline**).
- Tìm bằng ảnh = SigLIP2 **zero-shot** (phần ảnh không train): R@1 41,5 / R@10 69,7 (truy vấn ảnh người mặc).
- Đo thật: tìm chữ ~8–13 ms, tìm ảnh 55–95 ms khi thử đồ đang chạy; cả 2 service GPU dùng ~6,7/8 GB.

### A12. Dữ liệu sản phẩm cho web
- `products.jsonl` 6.116 sp do nhóm AI tự định nghĩa (tên, tên Việt, loại, giới, giá VND, ảnh, hỗ trợ thử đồ).
- **Dịch 5.265 tên tiếng Hàn sang Việt bằng LLM** (gpt-4.1-mini, temperature 0, có cache) ~0,25 USD.
- Gán `product_type` (14 enum của catalog) bằng luật từ khoá; quy đổi giá KRW × 18.
- Xuất **seed SQL** cho catalog-service (sp, 26.203 biến thể size, 16.738 ảnh, bảng size), đẩy ảnh lên MinIO.
- Sửa ảnh lỗi Biluxury (ảnh cận → ảnh toàn sp), tính lại đúng các vector bị ảnh hưởng.

### A13. Chatbot stylist (cổng 8003)
- **Controlled workflow**: LLM gọi tối đa 3 vòng trong **6 tool cố định** (tìm sp, chi tiết sp, giỏ hàng, phối kèm, chính sách, bảng size)
  rồi bắt buộc trả JSON `{answer, product_ids}` (structured output, temperature 0).
- **Server chỉ hiển thị id do tool trả về trong phiên và có trong catalog** → chặn LLM bịa sản phẩm.
- Tìm sp: xếp hạng **cả catalog** rồi mới lọc giá/giới/loại (sửa lỗi lọc giá sau truy hồi top-100).
- Chính sách (theo IVY moda) + ghi chú xu hướng Thu Đông 2026 có nguồn → không cho web search tự do.
- **Đánh giá**: 100 kịch bản viết TRƯỚC prompt (dev 30 / test 70) + 10 kịch bản tấn công (prompt injection, id bịa).
  So với 2 baseline: B1 (đưa sẵn ứng viên đúng) và B2 (RAG không tool).
- Dự phòng: OpenAI lỗi → Gemini Flash-Lite; cả hai lỗi → 503. Từ chối câu hỏi chính trị/ngoài chủ đề: gpt-4.1-mini từ chối 5/5 câu thử; Gemini lite vẫn trả lời một số câu.

### A14. Tích hợp và vận hành
- Gateway (Spring Cloud Gateway) route `/api/v1/ai/**` → `host.docker.internal:8001–8003`; thử đồ + chat cần đăng nhập (Keycloak).
- Frontend: nút thử đồ, khối tương tự/phối cùng, ô tìm AI (lỗi thì quay về tìm theo tên), tìm bằng ảnh, khung chat.
- **Kiểm thử đầu-cuối bằng Playwright** trên web thật: 12/12 bước PASS; smoke test 3 service 13/13.
- Dockerfile + docker-compose cho 3 service; mở firewall (ufw) cho container gọi ra máy.

### A15. Chi phí đã biết
Vast: so sánh 3 model ~5,5 USD, ft2 + ablation ~5 USD, ft3 ~3 USD (+ ft1, baseline). OpenAI: dịch tên + đánh giá ~1 USD.

---

## PHẦN B — Câu hội đồng có thể hỏi

### B1. Kiến trúc, triển khai
**Service AI đặt ở đâu?** Chạy trực tiếp trên máy có GPU (laptop RTX 4060 8 GB), ngoài docker. Backend Java chạy trong docker compose;
gateway gọi ra máy qua `host.docker.internal`. Có Dockerfile cho cả 3 service; image chatbot đã chạy thử, image GPU chưa build xong do thiếu ổ đĩa.

**Vì sao tách 3 service?** Khác tài nguyên (thử đồ, tìm kiếm cần GPU; chatbot chỉ gọi API), khác thư viện (thử đồ cần transformers cũ,
SigLIP2 cần bản mới → 2 môi trường Python), lỗi service này không kéo sập service kia, backend gọi qua HTTP như mọi microservice khác.

**Vì sao Python/FastAPI mà không Java?** Model viết bằng PyTorch; FastAPI nhẹ, tự sinh tài liệu API.

**Bảo mật?** Thử đồ và chat chỉ qua gateway có xác thực (Keycloak, token qua BFF); ảnh người dùng không lưu. Bản thân service AI không tự kiểm
token → dựa vào gateway + firewall (hạn chế: ai vào được mạng nội bộ là gọi thẳng được).

**Nhiều người dùng cùng lúc thì sao?** Mỗi service 1 tiến trình, có khoá → xử lý lần lượt. Thử đồ ~2,1 s/ảnh ≈ 0,5 yêu cầu/giây. Mở rộng: hàng
đợi + nhiều GPU/nhiều bản sao, index tìm kiếm chuyển sang vector DB dùng chung.

**Thêm sản phẩm mới thì tìm kiếm có thấy không?** Service có API PUT/DELETE, nhưng **backend hiện chưa gọi** → sản phẩm mới chưa vào index. Nói thẳng
là hạn chế tích hợp.

**Vì sao không pgvector như đề cương?** 6k sp, vector ~30 MB, nhân ma trận < 10 ms, không phụ thuộc DB. Sai khi catalog lên hàng trăm nghìn–triệu
sp hoặc chạy nhiều bản sao (index lệch nhau) → khi đó cần ANN (HNSW/FAISS/pgvector).

### B2. Chọn mô hình
**Vì sao DeCo-VTON, không IDM-VTON?** IDM cần 16,4 GB VRAM, máy triển khai chỉ 8 GB. Trong các model chạy được 8 GB, DeCo thắng chấm mù rõ
(72% vs FastFit 43%, CatVTON 19%) và nhanh (~2 s). Lưu ý: IDM không có trong chấm mù v2 → **không nói DeCo tốt ngang IDM**.

**Vì sao không CatVTON (cùng họ, nhẹ hơn)?** Chấm mù chỉ 19% dùng được; hay sửa lan ra ngoài món đồ.

**Vì sao full fine-tune UNet mà không LoRA?** *(Ý trả lời đề xuất — lý do này không được ghi lại lúc quyết định, tự xem có đồng ý không.)* Model 860M, full fine-tune vừa GPU thuê 24 GB, giống cách tác giả train; rủi ro "quên" được xử lý bằng
trộn DressCode + WiSE-FT. (LoRA được dùng ở SigLIP2 vì phải train trên máy 8 GB.)

**Vì sao SigLIP2 mà không CLIP?** SigLIP2 dùng sigmoid loss (mỗi cặp ảnh–chữ chấm độc lập, không cần batch rất lớn như softmax của CLIP), được train
đa ngôn ngữ nên có sẵn tiếng Việt. *Chưa đo CLIP trực tiếp* — nếu bị hỏi thì nói thẳng, chỉ so 3 kích cỡ SigLIP2.

**Vì sao so400m mà không base?** Tốt nhất cả trước và sau train (R@10 49,9 vs 45,4), phần chữ chỉ 1,34 GB VRAM, 13 ms/truy vấn → vừa 8 GB cùng thử đồ.

**Vì sao khoá phần ảnh?** (1) vector ảnh catalog tính một lần, không phải tính lại; (2) vừa 8 GB; (3) khó khăn chính nằm ở chữ tiếng Việt.
Hệ quả: tìm bằng ảnh là zero-shot.

**Vì sao gpt-4.1-mini?** Rẻ, hỗ trợ tool calling + structured output + temperature 0 (các model reasoning không đặt được temperature 0) → kết quả lặp lại được khi đánh giá.

**Vì sao không làm AI Agent tự do?** Agent nhiều bước khó dự đoán, khó đánh giá lặp lại, dễ bị prompt injection. Controlled workflow: code quyết định
luồng, LLM chỉ hiểu ý và viết câu trả lời; giới hạn 3 vòng tool; id sản phẩm bị kiểm ở server.

### B3. Dữ liệu
**Dữ liệu ở đâu ra, bản quyền?** Crawl ảnh công khai của shop (GVHD cho phép, dùng phi thương mại cho đồ án); DressCode/VITON-HD là dataset nghiên cứu
(DressCode cấm phát tán lại nên không đưa vào repo).

**Làm sạch thế nào, còn bẩn bao nhiêu?** Ghép cặp tự động + 3 lớp lọc (Keypoint R-CNN, SigLIP zero-shot, DensePose/SCHP), ngưỡng chọn bằng kiểm mắt.
Lỗi còn lại ~6% (48 cặp ngẫu nhiên). Catalog web vẫn còn < 1% ảnh chính là bao bì/ảnh nhiều món.

**Có rò rỉ train/test không?** Bộ đánh giá thử đồ = ảnh đời thường Tstars + 137 sp giữ riêng không train. Bộ đánh giá tìm kiếm = shop VN khác shop train,
bỏ cả sp cùng tên khác màu.

**Vì sao mất cân bằng nam/nữ?** Nguồn crawl nghiêng nam (Aristino, Musinsa) → bù bằng 29CM (nữ), giới hạn Aristino ≤ 1/3 phần nam.

### B4. Huấn luyện
**Loss phẳng (0,050 → 0,049) thì train có tác dụng không?** Loss diffusion tính trên t ngẫu nhiên nên nhiễu, không phản ánh chất lượng. Kiểm bằng loss trong
mask trên DressCode test (0,109 → 0,098) và cổng tự động + chấm mù.

**"Quên" (catastrophic forgetting) là gì, xử lý thế nào?** Fine-tune trên dữ liệu mới làm model kém đi ở dữ liệu cũ (DressCode tụt nhẹ ở ft1/ft2).
Xử lý: trộn 25% DressCode mỗi batch (ft3) + WiSE-FT α = 0,7.

**α = 0,7 chọn thế nào?** Thử α 0,5 và 0,7 trên bộ wild 150 + cổng tự động. Có thiên lệch chọn (chọn trên chính bộ đó) → số chính thức lấy từ chấm mù cuối trên ảnh mới.

**Ablation là gì, làm những cái nào?** Đổi đúng 1 yếu tố để biết nó có tác dụng không: tắt tăng cường mask (aug_p 0) → không đổi; trộn/không trộn
DressCode (ft3 vs ft2); SigLIP2 chỉ shop VN vs song ngữ.

### B5. Metric đo lường — ý nghĩa và hạn chế
| Metric | Đo gì | Hạn chế |
|---|---|---|
| **SSIM** ↑ | giống nhau về cấu trúc (độ sáng, tương phản, kết cấu) giữa ảnh sinh và ảnh thật | cần ảnh đáp án (paired); không bắt lỗi ngữ nghĩa |
| **LPIPS** ↓ | khoảng cách cảm nhận, so đặc trưng mạng nơ-ron (AlexNet) | vẫn cần paired; không đo được ảnh đời thường |
| **FID** ↓ | khoảng cách phân phối ảnh sinh vs ảnh thật (InceptionV3) | cần nhiều mẫu; n ≤ 300 chỉ so tương đối; KID âm ở n nhỏ → không dùng |
| **Chấm mù "dùng được"** | người thật đánh giá ảnh đời thường | chủ quan → nhiều người, ẩn tên model, đa số 2/3 |
| **Wilson 95% CI** | khoảng tin cậy của một tỉ lệ (tốt hơn công thức thường khi n nhỏ) | |
| **McNemar** | hai model chấm trên CÙNG mẫu: chỉ đếm mẫu bất đồng (A đúng B sai vs ngược lại) | p > 0,05 = chưa đủ bằng chứng khác nhau |
| **Recall@K** | truy vấn có tìm ra sp đúng trong top K không | chỉ có 1 đáp án/truy vấn → đánh giá thấp khi nhiều sp gần giống |
| **NDCG@10** | thưởng sp đúng ở hạng cao hơn (chia theo log hạng) | |
| **Success@K, P@10** (bộ gán nhãn tay) | có ≥ 1 sp "đúng ý" trong top K; tỉ lệ sp đúng ý trong top 10 | 1 người chấm, truy vấn tự soạn |
| **ProductIdValidity** | id LLM đưa ra có thật trong catalog không (trước/sau lọc) | sau lọc = 100% theo thiết kế |
| **ConstraintAdherence** | sp hiển thị đúng ràng buộc (giá, giới, loại) | chỉ kiểm trường catalog, không đo độ liên quan |
| **Coverage** | trả lời đủ yêu cầu (vd ≥ 3 sp khi được hỏi tìm) | luật chấm tự động, còn lỏng |
| **Groundedness** | số tiền trong câu trả lời khớp dữ liệu (±2%) | chỉ kiểm số tiền |
| **Latency / VRAM** | giây/yêu cầu, bộ nhớ GPU đỉnh | đo trên laptop, GPU từng bị kẹt xung → phải đo lúc máy ổn định |

### B6. Hạn chế và hướng phát triển (nói chủ động trước khi bị hỏi)
- Thử đồ: không đổi được độ dài đồ (quần dài → váy/short), tư thế khó, đầm chỉ 52%; cần dữ liệu cặp chéo loại (CrossVTON, BooW-VTON).
- Chấm mù cuối chưa có ý nghĩa thống kê (142 mẫu).
- Tìm bằng ảnh và phối kèm là zero-shot/baseline; trên catalog Hàn chưa chứng minh model train tốt hơn.
- Chatbot: giỏ hàng do frontend gửi kèm (từ 28/11), chưa lấy từ backend nên khách tự sửa được giỏ gửi lên (chỉ ảnh hưởng câu trả lời của chính họ, id vẫn kiểm với catalog); dự phòng Gemini chưa đánh giá; giá lấy từ file tĩnh.
- Index tìm kiếm chưa đồng bộ với catalog; service chưa tự xác thực; chưa đo P95/P99 dưới tải.

---

## PHẦN C — Bẫy: không được nói quá

### Báo cáo (Google Doc) đang ghi lệch — sửa trước khi nộp, nếu không câu trả lời đúng sẽ mâu thuẫn với chính báo cáo
- **4.3.3** ghi "backend gọi PUT/DELETE cập nhật chỉ mục" → sai: catalog-service không gọi, gateway không có route.
- **4.5.4** ghi "70 kịch bản chỉ chạy một lần" → sai: chạy 07/11 và 10/11, prompt chỉnh sau khi xem lỗi test.
- **Bảng 4.10** còn trống.
- **KẾT LUẬN** còn CLIP ViT-B-32 và VNPay (của bản mẫu).
- **Chương 1** còn Eureka (repo không có) và pgvector.
- Chương 4 nhắc Chương 5 nhưng chưa có Chương 5; tab "Đề cương" mục 4.4 còn IDM-VTON/VITON-HD/LoRA.


| Đừng nói | Nói đúng |
|---|---|
| "Model fine-tune tốt hơn có ý nghĩa" | "Cải thiện nhất quán (63% → 68%, áo 69% → 79%) nhưng chưa có ý nghĩa thống kê (p 0,18; áo p 0,062)" |
| "Tỉ lệ dùng được 72%" (bỏ đầm) | 72% là con số sau khi bỏ đầm, mà quyết định bỏ đầm lại dựa trên chính bộ chấm đó → bị chọn lọc; phải báo cả bảng 142 mẫu |
| "DeCo tốt bằng IDM-VTON" | "Tốt nhất trong các model chạy được 8 GB" |
| "Tìm bằng ảnh đã được fine-tune" | Phần ảnh bị khoá → zero-shot |
| "Gợi ý phối đồ thông minh" | Baseline cosine ảnh + luật áo ↔ quần, chưa đo chất lượng |
| "Câu tiếng Việt dịch cho H&M làm tăng tiếng Việt" | Mức tăng đến từ dữ liệu shop VN |
| "Test chatbot 70 kịch bản chạy một lần" | Chạy 2 lần (07/11 và 10/11), prompt có chỉnh sau lần đầu → báo cả hai: 97,1% vs B2 87,1% (p 0,016) và 82,9% (p 0,0063) |
| "Chatbot hơn baseline" (chung chung) | Hơn B2 có ý nghĩa; so với B1 không khác ý nghĩa (p 0,25) → lợi ích ở truy hồi + lọc bằng tool |
| "Backend tự cập nhật index" | Có API nhưng backend chưa gọi |
| "Dự phòng Gemini đảm bảo chất lượng" | Chưa đánh giá trên bộ kịch bản; thử tay còn vi phạm luật |
| Ảnh demo đẹp = chất lượng chung | Ảnh demo là ca tốt nhất được chọn; số chung là 68% |

> Chi tiết bên trong DeCo-VTON (đầu vào 9 kênh, loss nửa người) lấy từ việc đối chiếu paper khi viết code train — mở lại paper DeCo-VTON
> để chắc trước khi trình bày.
