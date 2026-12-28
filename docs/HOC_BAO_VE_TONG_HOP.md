# TÀI LIỆU HỌC ĐỂ BẢO VỆ ĐỒ ÁN — PHẦN AI (Nguyễn Xuân Hải)

> Tài liệu riêng để ôn, không nộp. Viết ngày 18/12/2026, khớp với slide bảo vệ và quyển hiện tại
> (hệ thống bản mới: pgvector, RabbitMQ, Redis, JWT). Ngày bảo vệ: **27/12/2026**.

---

## PHẦN 0 — HƯỚNG DẪN CHO CLAUDE (đọc trước khi dạy)

Bạn là gia sư giúp mình (sinh viên Nguyễn Xuân Hải) chuẩn bị bảo vệ đồ án tốt nghiệp ngày 27/12. Mình làm phần AI nhưng
nhiều đoạn code do AI hỗ trợ viết, nên mình **chưa hiểu sâu**. Mục tiêu: hiểu đủ để trả lời câu "tại sao" của hội đồng,
không học vẹt.

Cách dạy:
1. Dạy **từng bài một** theo PHẦN 12 (lộ trình). Mỗi bài: giải thích ngắn, dễ hiểu, dùng ví dụ đời thường, rồi hỏi mình
   2–4 câu kiểm tra. **Chờ mình trả lời rồi mới chấm**, không đưa đáp án trước.
2. Khi chấm: chỉ thẳng chỗ sai, chỗ nói quá, chỗ mâu thuẫn với số liệu trong tài liệu này. Đừng khen cho vui.
3. Đóng vai **hội đồng phản biện khó tính** khi mình yêu cầu "thi thử": hỏi từng câu, hỏi vặn tiếp theo câu trả lời của mình.
4. **Số liệu trong tài liệu này là nguồn đúng duy nhất.** Không tự bịa số, không dùng kiến thức chung để "sửa" số của đồ án.
   Nếu câu hỏi nằm ngoài tài liệu, nói rõ "tài liệu không có, cần kiểm lại trong quyển/code".
5. Kiến thức nền (diffusion, embedding…) thì được giải thích thêm bằng hiểu biết chung, nhưng giữ ở mức đủ để bảo vệ.
6. Trả lời bằng tiếng Việt.

---

## PHẦN 1 — THÔNG TIN CHUNG

- **Đề tài:** Hệ thống thương mại điện tử thời trang tích hợp AI thử đồ thông minh. Học viện CNBCVT, khoa CNTT.
- **GVHD:** ThS. Nguyễn Quang Huy. **Sinh viên:** Nguyễn Xuân Hải (B22DCCN271), Trương Quang Vinh (B22DCCN906).
- **Phân công:** Vinh làm hệ thống (backend, frontend, nghiệp vụ). Hải làm **3 dịch vụ AI** và tích hợp AI vào web.
- **Slide (15 trang):** trang 1–8 Vinh trình bày (động lực, mục tiêu, khảo sát, yêu cầu, kiến trúc, thiết kế, công nghệ);
  **trang 9–15 Hải trình bày**: phương pháp thử đồ, phương pháp tìm kiếm + chatbot, kết quả số liệu, ví dụ, đánh giá,
  đóng góp/hạn chế, tổng kết. Demo bằng video riêng.

**Câu tóm tắt 30 giây (phải thuộc):**
> Nhóm xây dựng website bán quần áo theo kiến trúc vi dịch vụ. Phần nghiệp vụ gồm 5 dịch vụ, đơn hàng–tồn kho–thanh toán
> đồng bộ bằng Saga + Outbox. Phần AI gồm 3 dịch vụ tách riêng: (1) **thử đồ ảo** — đóng góp chính, tinh chỉnh DeCo-VTON
> trên 5.919 cặp ảnh tự thu thập, chạy trong 8 GB VRAM; (2) **tìm kiếm tiếng Việt bằng chữ hoặc ảnh** — đóng góp thứ hai,
> tinh chỉnh SigLIP2, R@10 tiếng Việt từ 38,0% lên 49,9%; (3) **chatbot tư vấn** — luồng có kiểm soát, gọi LLM qua 6 công cụ
> chỉ đọc. Gợi ý sản phẩm chỉ là phương pháp cơ sở (baseline).

**Thứ tự ưu tiên đã chốt từ đầu:** Thử đồ > Tìm kiếm > Tích hợp > Chatbot > Gợi ý. Gợi ý **không phải đóng góp nghiên cứu**.

---

## PHẦN 2 — KIẾN THỨC NỀN (giải thích bình dân)

### 2.1 Mô hình khuếch tán (diffusion)
- **Lúc train:** lấy ảnh thật, rắc nhiễu ngẫu nhiên vào ở một mức t (t lớn = nhiễu nhiều). Mạng học **đoán ra phần nhiễu**
  đã rắc. Loss = sai số giữa nhiễu đoán và nhiễu thật.
- **Lúc sinh ảnh:** bắt đầu từ nhiễu thuần, mỗi bước gỡ bớt một ít nhiễu. Đồ án dùng **10 bước**.
- **Latent:** không làm trên điểm ảnh mà trên bản nén của ảnh (do VAE nén, nhỏ hơn 8 lần mỗi chiều) → nhanh, nhẹ.
  Đây là họ Stable Diffusion (SD 1.5).
- **UNet:** kiến trúc mạng đoán nhiễu, hình chữ U: nén xuống rồi phóng lên, có đường tắt (skip connection) nối hai bên để
  giữ chi tiết. UNet của DeCo-VTON có **859,5 triệu tham số**.
- **Inpainting:** chỉ vẽ lại vùng bị che (mask), phần còn lại giữ nguyên. Thử đồ = inpainting vùng quần áo, có điều kiện
  là ảnh món đồ.
- **CFG (classifier-free guidance), đồ án dùng 2,5:** mỗi bước chạy model 2 lần — có ảnh đồ và không có ảnh đồ — rồi đẩy
  kết quả ra xa bản "không có đồ". Số càng lớn thì càng bám ảnh đồ, nhưng lớn quá thì ảnh gắt, giả. Muốn dùng CFG thì lúc
  train phải thỉnh thoảng bỏ điều kiện: đồ án **bỏ ảnh đồ 10% số mẫu**.

### 2.2 Tinh chỉnh (fine-tune)
- **Full fine-tune:** cập nhật toàn bộ trọng số. Mạnh, nhưng tốn bộ nhớ và dễ "quên".
- **LoRA:** đóng băng trọng số gốc, chỉ học thêm hai ma trận nhỏ hạng r (W + A·B). Ít tham số train → ít bộ nhớ cho
  gradient và optimizer → train được trên GPU nhỏ. Đồ án dùng LoRA r=16 cho SigLIP2 (vì train trên laptop 8 GB),
  dùng full fine-tune cho DeCo-VTON (thuê GPU ~24 GB).
- **Catastrophic forgetting ("quên"):** train trên dữ liệu mới làm model kém đi ở dữ liệu cũ.
- **WiSE-FT:** trộn trọng số: `W = W_gốc + α·(W_tinh_chỉnh − W_gốc)`. α = 0 → model gốc; α = 1 → model tinh chỉnh;
  α = 0,7 → đi 70% quãng đường về phía model mới. Giữ phần học được, bớt phần quên. **Không tốn GPU** (chỉ là phép cộng
  trọng số).
- **Ablation:** thí nghiệm đổi đúng **một** yếu tố để xem yếu tố đó có tác dụng không.

### 2.3 Embedding và tìm kiếm theo nghĩa
- **Embedding (vector):** mỗi ảnh/câu biến thành một dãy số (ở đây 1.152 chiều). Hai thứ giống nghĩa → vector gần nhau.
- **Cosine similarity:** đo góc giữa hai vector; càng gần 1 càng giống.
- **CLIP / SigLIP:** model có 2 nhánh mã hoá — ảnh và chữ — được train để ảnh và câu mô tả của nó nằm gần nhau. Nhờ vậy
  gõ chữ tìm được ảnh, đưa ảnh tìm được ảnh.
- **CLIP dùng softmax loss:** so mỗi ảnh với *tất cả* câu trong batch → cần batch rất lớn.
  **SigLIP dùng sigmoid loss:** chấm từng cặp ảnh–chữ độc lập (đúng cặp / sai cặp) → train ổn với batch nhỏ hơn.
  SigLIP2 được train đa ngôn ngữ nên có sẵn chút tiếng Việt.
- **Zero-shot:** dùng model gốc, không train thêm.
- **pgvector:** phần mở rộng của PostgreSQL để lưu vector và tính khoảng cách bằng SQL (toán tử `<=>` = khoảng cách cosine).
  **HNSW / IVF** là chỉ mục *xấp xỉ* để tìm nhanh khi có hàng triệu vector. Đồ án có 6.437 vector nên **so với toàn bộ**
  (chính xác, không xấp xỉ).

### 2.4 Độ đo
| Độ đo | Ý nghĩa | Lưu ý |
|---|---|---|
| **SSIM** ↑ | giống ảnh đáp án về cấu trúc (sáng, tương phản, kết cấu) | cần ảnh đáp án (paired) |
| **LPIPS** ↓ | khác nhau theo cảm nhận, so đặc trưng mạng nơ-ron | cần ảnh đáp án |
| **FID** ↓ | khoảng cách phân phối ảnh sinh vs ảnh thật | cần nhiều mẫu |
| **Chấm mù "dùng được"** | người xem không biết ảnh của model nào, chấm có/không dùng được | dùng cho ảnh đời thường (không có đáp án) |
| **Recall@K (R@K)** | sản phẩm đúng có nằm trong top K không | chỉ có 1 đáp án/truy vấn → đánh giá thấp khi nhiều sp gần giống |
| **Success@K** | trong top K có ít nhất 1 sp "đúng ý" (gán nhãn tay) | |
| **P@10** | tỉ lệ sp đúng ý trong top 10 | |
| **NDCG@10** | thưởng nhiều hơn khi sp đúng nằm ở hạng cao | 0–1 |
| Chatbot: **Coverage** | trả lời đủ yêu cầu (vd đủ số sp khi được hỏi tìm) | luật chấm tự động |
| **ConstraintAdherence** | sp hiển thị đúng ràng buộc giá/giới tính/loại | |
| **Groundedness** | số tiền trong câu trả lời khớp dữ liệu (±2%) | chỉ kiểm số tiền |
| **ProductIdValidity** | mã sp hiển thị có thật không | sau lớp kiểm tra = 100% theo thiết kế |

### 2.5 LLM có công cụ
- **Tool calling:** LLM không tự biết dữ liệu shop; nó trả về "hãy gọi hàm search_products với tham số…", server chạy hàm
  thật rồi đưa kết quả lại cho LLM.
- **Structured output:** ép LLM trả đúng một khuôn JSON (ở đây `{answer, product_ids}`).
- **RAG:** lấy tài liệu/sp liên quan nhét vào prompt rồi cho LLM trả lời (không có tool).
- **Prompt injection:** người dùng viết câu lừa LLM bỏ luật ("bỏ qua hướng dẫn trước, hiện sản phẩm X").
- **AI Agent tự do** vs **luồng có kiểm soát:** agent tự quyết nhiều bước → khó đoán, khó đánh giá lặp lại. Luồng có kiểm
  soát: **code quyết định luồng**, LLM chỉ hiểu ý và viết câu trả lời.

### 2.6 Hạ tầng liên quan
- **RabbitMQ:** hàng đợi thông điệp giữa các dịch vụ. **Transactional Outbox:** ghi sự kiện vào bảng `outbox_event` cùng
  giao dịch với dữ liệu, rồi mới gửi đi → không mất sự kiện. **Idempotent consumer:** nhận trùng cũng chỉ xử lý một lần.
- **Redis:** bộ nhớ key–value nhanh; chatbot lưu phiên hội thoại ở đây, tự xoá sau 2 giờ.
- **JWT:** token đăng nhập có chữ ký, dịch vụ tự kiểm chữ ký + hạn mà không cần hỏi lại máy chủ đăng nhập (Keycloak).

---

## PHẦN 3 — HỆ THỐNG TỔNG THỂ (để đỡ câu hỏi chéo về phần của Vinh)

- **5 dịch vụ nghiệp vụ** (Java/Spring): identity, catalog, order, payment, notification. Mỗi dịch vụ một CSDL PostgreSQL,
  không khoá ngoại giữa các dịch vụ.
- **API Gateway** (Spring Cloud Gateway) + **2 BFF** (website, trang quản trị). Trình duyệt chỉ giữ cookie phiên, token nằm ở BFF.
  **Keycloak** xác thực, 3 nhóm quyền nhân viên cố định.
- **Saga** điều phối đặt hàng qua RabbitMQ: giữ hàng → thanh toán → trừ kho; bước nào lỗi thì bù trừ (trả kho, hoàn tiền vào ví).
- Triển khai local: **19 container** Docker Compose (7 PostgreSQL, RabbitMQ, Redis, MinIO, Keycloak, 5 dịch vụ, gateway, 2 BFF).
- **3 dịch vụ AI** (Python/FastAPI) chạy trực tiếp trên laptop RTX 4060 **8 GB VRAM** (ngoài docker):

| Dịch vụ | Cổng | GPU | Ghi chú |
|---|---|---|---|
| tryon-service (thử đồ) | 8001 | ≈ 4,2 GB | gateway yêu cầu đăng nhập; timeout 60 s |
| search-service (tìm kiếm + gợi ý) | 8002 | ≈ 2,4 GB | dữ liệu trong `ai_database` (pgvector); timeout 5 s |
| chatbot-service | 8003 | không cần | tự kiểm JWT, phiên ở Redis; timeout 30 s |

Tổng VRAM khi chạy chung ≈ **6,7 GB** (đo bằng nvidia-smi, gồm cả CUDA context).

**Vì sao tách AI khỏi nghiệp vụ / tách 3 dịch vụ?**
- Khác tài nguyên (2 cái cần GPU, chatbot chỉ gọi API ngoài).
- Khác thư viện (thử đồ cần bản transformers cũ, SigLIP2 cần bản mới → không chung một môi trường Python được).
- Lỗi/chậm ở AI không làm sập việc mua bán: AI tìm kiếm lỗi → web vẫn tìm theo tên; LLM lỗi → ẩn chatbot, mua hàng bình thường.
- Backend gọi qua HTTP như mọi dịch vụ khác.

**Vì sao Python/FastAPI?** Model viết bằng PyTorch; FastAPI nhẹ, tự sinh tài liệu API.

---

## PHẦN 4 — MÔ-ĐUN 1: THỬ ĐỒ ẢO (đóng góp chính)

### 4.1 Bài toán
Đầu vào: ảnh người + ảnh món đồ (trải phẳng). Đầu ra: ảnh người đó mặc món đồ, **giữ nguyên mặt, tay, dáng, nền**.
Phạm vi: **áo, quần dài, quần short, chân váy** — mỗi lần một món. **Không hỗ trợ đầm** (chất lượng thấp, xem 4.6).

### 4.2 Chọn mô hình nền — vì sao DeCo-VTON
1. Lúc đầu (đề cương) định dùng **IDM-VTON**, đã đo baseline trên VITON-HD. Nhưng IDM cần **≈ 16,4 GB VRAM**.
2. Ràng buộc triển khai (chốt 11/10): web chạy trên **laptop 8 GB**, thời gian chờ vài giây → mọi model > 8 GB bị loại.
3. Khảo sát lại các model mới, chạy thử trên 4060 rồi **chấm mù 150 ảnh đời thường**, 3 người chấm, tiêu chí "dùng được/không":

| Model | Tất cả | Áo | Quần/chân váy | Đầm | Thời gian/ảnh |
|---|---|---|---|---|---|
| **DeCo-VTON** | **72%** | 86% | 62% | 68% | 2,4 s |
| FastFit | 43% | 64% | 24% | 42% | 10 s |
| CatVTON | 19% | 24% | 22% | 12% | 2,0 s |
| Mobile-VTON | 12% | 12% | – | – | 6 s (chỉ chấm áo) |

→ Chọn **DeCo-VTON** (SD 1.5 inpainting, 512×384, 10 bước, CFG 2,5). Đề cương đã sửa theo và được chấp nhận (02/11).

⚠️ IDM-VTON **không có** trong lần chấm này → chỉ nói "tốt nhất trong các model chạy được 8 GB", **không nói "tốt bằng IDM"**.

**Ý tưởng DeCo-VTON** (theo bài báo, arXiv 2511.18775 — nên đọc lướt lại): ghép ảnh người và ảnh đồ **chồng theo chiều cao**
thành một ảnh đôi. Đầu vào UNet có **9 kênh**: [latent nhiễu (người ⊕ đồ) | mask (⊕ 0) | latent sạch (người-bị-che ⊕ đồ)].
Model "nhìn" nửa có món đồ để vẽ lại vùng quần áo ở nửa người. Không cần mạng riêng để mã hoá đồ như IDM-VTON → nhẹ hơn.
Lúc train, **loss chỉ tính trên nửa người** ("decouple").

### 4.3 Dữ liệu tự thu thập — 5.919 cặp
- **Nguồn:** shop thời trang châu Á: Musinsa, 29CM (Hàn), Aristino, Biluxury, Torano, NEM, Dottie, Marc, Chicland (VN, nền tảng
  Haravan/Shopify có API danh sách sp công khai). GVHD cho phép crawl, dùng phi thương mại cho đồ án.
- **Vì sao tự thu thập?** Dataset có sẵn (VITON-HD, DressCode) là người mẫu phương Tây, ảnh studio; web của nhóm định vị
  thời trang châu Á.
- **Tách và ghép cặp tự động:** mỗi sp có nhiều ảnh lẫn lộn.
  - Ảnh người mặc: **Keypoint R-CNN** (17 khớp), phải thấy đủ khớp theo loại đồ, quay mặt trước.
  - Ảnh đồ trải phẳng: tách nền theo màu viền ảnh; loại ảnh cận, ảnh nhiều món.
  - Ghép: mỗi ảnh người chọn ảnh đồ có **màu trung bình gần nhất** (để đúng biến thể màu).
- **Lọc 3 lớp:** Keypoint R-CNN (ảnh "đồ" thực ra có người, ảnh 2 người…) → **SigLIP zero-shot** (ảnh nhiều món, cận vải, trang chữ)
  → **DensePose + SCHP** (đo vùng da, bắt áo cộc mà tay bị che…). Ngưỡng chọn bằng cách xem mẫu bằng mắt, không đặt bừa.
- **Cân bằng:** nam/nữ, giới hạn một hãng nhiều ảnh na ná nhau, bỏ đồ truyền thống.
- **Kết quả:** 5.919 cặp — Nam áo 1.553, Nam quần 866, Nữ áo 1.194, Nữ quần/váy/short 1.644, Nữ đầm 662.
  Lỗi còn lại ước ~6% (kiểm 48 cặp ngẫu nhiên).
- **Giữ riêng 137 sản phẩm không train** để chấm mù cuối → chống rò rỉ (không chấm trên thứ model đã thấy).

### 4.4 Tinh chỉnh
- Tác giả **không phát hành code train** → tự viết lại theo bài báo, đối chiếu với pipeline suy luận chính thức (kiểm tra
  forward khớp cách checkpoint được train).
- Cấu hình: **toàn bộ UNet** 859,5 triệu tham số, AdamW lr 1e-5, bf16, **2.000 bước, batch 32**, ≈ 23,7 GB GPU, DREAM λ = 10,
  bỏ ảnh đồ 10% (để dùng CFG). Thuê GPU Vast.ai (H100, RTX PRO 6000). Chi phí: ft2 + ablation ≈ 5 USD, ft3 ≈ 3 USD.
- Tiền xử lý lúc train **giống hệt** lúc chạy dịch vụ → không lệch giữa train và thật.

| Lần | Thay đổi | Kết quả |
|---|---|---|
| ft1 | 5.465 cặp crawl | tốt hơn ở quần/đầm, kém ở áo (còn giữ tay áo dài cũ) |
| ft2 | thêm đầm, lọc thêm | ngang ft1 |
| ft2 tắt tăng cường mask (ablation) | đổi đúng 1 yếu tố | **giống hệt ft2** → kết quả âm, vẫn ghi vào báo cáo |
| **ft3** | trộn thêm **2.000 cặp DressCode** (~25% mỗi batch) | xoá gần hết phần "quên" |

- Sau đó **WiSE-FT α = 0,7** → model triển khai, trong quyển gọi là **DeCo-FT** (trong code/file kết quả tên là `ft3_a07`).
- α chọn bằng cách thử 0,5 và 0,7 trên bộ 150 ảnh + cổng kiểm tự động. Có thiên lệch (chọn trên chính bộ đó) → **số chính
  thức lấy từ chấm mù cuối trên ảnh mới**.

**Nguyên nhân gốc của lỗi còn lại (câu ghi điểm):** dữ liệu cặp luôn là "đồ trên người = đồ trải phẳng", nên model **chưa bao giờ
học đổi độ dài/dáng** (short → quần dài, quần dài → váy). Đây là giới hạn của dữ liệu, không phải lỗi code. Hướng sửa: dữ liệu cặp
chéo loại.

**Loss gần như phẳng (0,050 → 0,049) thì train có tác dụng không?** Loss diffusion tính ở t ngẫu nhiên nên rất nhiễu, không
phản ánh chất lượng. Kiểm bằng cách khác: loss trong mask trên DressCode test (0,109 → 0,098), cổng tự động, chấm mù.

### 4.5 Đánh giá DeCo-FT
**a) Chấm mù cuối — 142 mẫu mới** (sp giữ riêng + ảnh người đời thường Tstars), luật chọn mẫu đặt **trước** khi sinh ảnh.
Mỗi mẫu: ảnh của model gốc và DeCo-FT, thứ tự A/B xáo ngẫu nhiên; **3 người chấm** (Hải, Vinh và 1 người ngoài nhóm —
**không phải chuyên gia**); "dùng được" = ≥ 2/3 người đồng ý.

| | Tất cả | Áo | Quần, váy, short | Đầm |
|---|---|---|---|---|
| Gốc | 63% | 69% | 65% | 52% |
| **DeCo-FT** | **68%** | **79%** | 67% | 52% |

Chỉ **14 mẫu khác kết quả: 10 nghiêng về DeCo-FT, 4 về gốc**.

**b) Khảo sát 109 người xem, 15 cặp ảnh** (sinh viên, Google Form): lượt chọn DeCo-FT 40% / gốc 27% / ngang 33%.
Theo cặp: DeCo-FT **thắng 10, thua 5**. Theo người: 83 người chọn DeCo-FT nhiều hơn, 18 chọn gốc, 8 ngang.

**c) Không suy giảm trên dữ liệu gốc:** SSIM/LPIPS trên 300 cặp DressCode, DeCo-FT không kém model gốc ở loại nào
(vd áo 0,9463/0,0209 so với 0,9460/0,0210).

**d) Hai lỗi đặc trưng (cổng tự động):** thử áo cộc mà còn tay áo dài cũ: **0/21**; thử quần dài mà ra chân trần: **0/14**
(gốc 0/21 và 1/14; ft1 từng là 2/21 và 3/14).

**Câu kết luận trung thực:** *"Cải thiện nhất quán, rõ nhất ở áo (+10 điểm %), nhưng 142 mẫu và 15 cặp còn ít nên chưa đủ
khẳng định chắc chắn."* Nếu bị hỏi thẳng "có ý nghĩa thống kê không": **chưa** (kiểm định cặp McNemar p ≈ 0,18; áo p ≈ 0,06;
khảo sát theo cặp p ≈ 0,07). Quyển **không ghi p-value**, chỉ ghi số đếm — chỉ nói p khi bị hỏi.

### 4.6 Dịch vụ thử đồ (5 bước, 512×384)
1. **Chuẩn hoá:** cắt ảnh người về tỉ lệ 3:4.
2. **Kiểm tra:** đếm người bằng DensePose, từ chối nếu 0 hoặc nhiều người (bắt 38/50 ảnh ghép 2 người, 0/300 từ chối nhầm).
3. **Mặt nạ:** AutoMasker (DensePose + SCHP) xác định vùng cần thay; **quần dài thì kéo mask tới mắt cá** (mask theo dáng —
   sửa ca người mặc short thử quần dài).
4. **Sinh ảnh:** DeCo-FT, 10 bước khử nhiễu, CFG 2,5.
5. **Dán lại:** chỉ dán vùng mask lên ảnh gốc → mặt, tay, nền giữ nguyên.

Chỉ nhận các loại áo/quần/chân váy; đầm → báo lỗi 400. Ảnh người dùng không lưu lại.
Thời gian: đo trong script (model nạp sẵn, gồm tạo mask 0,24 s + sinh ảnh 2,15 s) ≈ **2,4 s**; trên web (bấm nút → thấy ảnh) **3,2–3,3 s**.
VRAM ≈ 4,2 GB.

**Vì sao bỏ đầm?** Chấm mù cuối đầm chỉ 52% ở cả hai model. Web là của đồ án nên được chọn hỗ trợ loại nào cho kết quả tốt.

---

## PHẦN 5 — MÔ-ĐUN 2: TÌM KIẾM VÀ GỢI Ý (đóng góp thứ hai)

### 5.1 Bài toán
Khách gõ câu tiếng Việt (có dấu, không dấu, viết tắt), tiếng Anh, hoặc tải ảnh lên → tìm sp phù hợp trong catalog.

### 5.2 Vì sao SigLIP2 so400m, vì sao phải tinh chỉnh
- Thử zero-shot 3 cỡ SigLIP2 (base, large, so400m) → **so400m tốt nhất**, vừa 8 GB cùng thử đồ.
- *Chưa so trực tiếp với CLIP* — nếu bị hỏi thì nói thẳng; lý do chọn SigLIP2: sigmoid loss + được train đa ngôn ngữ.
- Trên tiếng Anh (H&M) model gốc đã khá (R@10 ~80%), nhưng trên **tiếng Việt chỉ 38%** → khó khăn chính là **chữ tiếng Việt**
  và tên sp shop VN, không phải "đồ thời trang".
- Thử **dịch truy vấn sang tiếng Anh rồi tìm**: R@10 câu ngắn lại **giảm 38,0% → 27,1%** → dịch không phải lời giải.

### 5.3 Bộ đánh giá tự xây (không dùng để train)
- **2.476 sản phẩm từ 7 shop VN** (nemshop, aristino, canifa, biluxury, marcfashion, torano, dottie), 1 ảnh/sp.
- Truy vấn **ngắn** = tên sp; **dài** = tên + mô tả; **"ngắn, ảnh trải phẳng"** = 865 sp mà ảnh là ảnh đồ trải phẳng.
- Bỏ sp trùng tên (khác màu) — và cũng không cho chúng vào dữ liệu train → chống rò rỉ.
- Thêm **121 truy vấn tự soạn, gán nhãn tay** trên dữ liệu website (pool top-10 của hai model, xáo thứ tự, người chấm
  không biết model nào).

### 5.4 Cách tinh chỉnh
- **Dữ liệu train:** H&M (~16k ảnh; câu Anh + câu Việt ngắn sinh theo mẫu từ thuộc tính + mô tả dịch máy) + **16 shop VN khác**
  (~15,7k ảnh, khác shop với bộ đánh giá). Shop degrey.vn làm tập val để chọn epoch.
- **Khoá phần ảnh**, chỉ **LoRA r = 16 cho phần chữ**, sigmoid loss, gradient checkpointing. Train **30–60 phút trên laptop 8 GB**,
  không tốn tiền GPU.
- **Vì sao khoá phần ảnh?** (1) vector ảnh của catalog tính một lần, không phải tính lại khi đổi model chữ; (2) vừa 8 GB;
  (3) khó khăn nằm ở chữ tiếng Việt. **Hệ quả: tìm bằng ảnh là zero-shot** (model gốc).
- Quy tắc mã hoá bắt buộc: chữ thường, pad cố định 64 token (sai là tụt độ chính xác mà không báo lỗi).

### 5.5 Kết quả
**R@10 trên bộ tiếng Việt 2.476 sp:**

| | Câu ngắn | Ngắn, ảnh trải phẳng | Câu dài |
|---|---|---|---|
| SigLIP2 gốc | 38,0% | 22,7% | 33,5% |
| **Tinh chỉnh song ngữ** | **49,9%** | **37,5%** | **53,7%** |

- Tiếng Anh (H&M val): R@10 86,3% → 94,4% (không bị quên tiếng Anh).
- **121 truy vấn gán nhãn:** Success@1 56,2% → **74,4%**; Success@10 90,1% → 92,6%; P@10 58,4% → 68,3%;
  NDCG@10 0,796 → 0,863. Tăng mạnh ở truy vấn không dấu/viết tắt (NDCG 0,716 → 0,925); **giảm nhẹ ở nhóm chất liệu**
  (0,773 → 0,742).
- **Ablation dữ liệu:** bản chỉ train shop VN được R@10 câu ngắn 50,5% — gần bằng bản song ngữ → **mức tăng tiếng Việt đến
  chủ yếu từ ảnh + tên thật của shop VN**, không phải từ câu Việt dịch cho H&M. Chọn bản song ngữ vì tốt hơn ở ảnh trải phẳng
  (37,5 vs 36,0) và câu dài (53,7 vs 52,7) và giữ tiếng Anh; chênh ở câu ngắn (49,9 vs 50,5) không đáng kể.
- **Tìm bằng ảnh (model gốc):** R@10 69,7%; khi lọc đúng loại đồ: R@1 43,1%, R@10 71,9%. Truy vấn là ảnh của cửa hàng nên
  kết quả lạc quan hơn ảnh khách tự chụp.

### 5.6 Hệ thống tìm kiếm trên web (bản hiện tại)
1. **Chuẩn bị trước:** 6.437 ảnh của 6.020 sp → vector, lưu trong **PostgreSQL + pgvector** (`ai_database`) kèm tên, hãng, loại,
   giới tính, giá, màu.
2. **Truy vấn:** câu → mã hoá bằng bộ mã hoá chữ đã tinh chỉnh; ảnh → bộ mã hoá ảnh gốc.
3. **So khớp:** cosine trong pgvector, **so với toàn bộ vector** (6.437 cái, không cần chỉ mục xấp xỉ → kết quả chính xác).
   Lọc loại, giới tính (unisex giữ lại), giá **ngay trong câu SQL**. Điểm của một sp = ảnh giống nhất của sp đó.
4. **Tìm kiếm lai (một ô):** website gọi **song song** AI và tìm theo tên. **Sp khớp tên đứng trước**, trong mỗi nhóm xếp theo điểm
   AI; kết quả AI điểm quá thấp bị cắt. **AI lỗi → vẫn trả kết quả tìm theo tên.** Ngưỡng cắt chọn bằng mắt; phần trộn này
   **chưa được đánh giá định lượng** (số liệu 5.5 là của riêng model).
5. **Đồng bộ:** nhân viên thêm/sửa/ẩn sp → catalog ghi outbox → **RabbitMQ** → search-service đọc lại sp, cập nhật pgvector,
   chỉ tính lại vector khi ảnh đổi. Đã thử: cập nhật ≤ 8 s; lỗi tạm thời thử lại 5 lần trước khi vào hàng đợi lỗi (DLQ).
   ⚠️ Giới hạn của phép thử: sự kiện được **chèn tay vào bảng `outbox_event`**, chưa thử bằng thao tác bấm trên trang quản trị
   (cần OTP admin). Còn 34 sp mẫu `prod-*` của Vinh chưa có vector. Sự kiện lỗi kéo dài vẫn phải xử lý DLQ bằng tay.

**Vì sao pgvector?** Dữ liệu AI nằm trong CSDL như các dịch vụ khác, lọc bằng SQL, đồng bộ được với catalog qua sự kiện.
Khi catalog lên hàng trăm nghìn sp thì thêm chỉ mục HNSW.

### 5.7 Gợi ý (phương pháp cơ sở — KHÔNG phải đóng góp)
- **Sản phẩm tương tự:** cùng loại + cùng giới tính, cosine vector ảnh, bỏ bản khác màu của chính sp đó.
- **Phối kèm:** áo ↔ quần/chân váy, cosine vector ảnh.
- Kiểm tra tự động: không vi phạm ràng buộc nhóm, giới tính, trùng mẫu; trả kết quả trong vài mili-giây.
- **Hạn chế:** phối theo độ giống hình ảnh nên **hay cùng tông màu**; chưa có người dùng đánh giá; chưa dùng lịch sử mua.

---

## PHẦN 6 — MÔ-ĐUN 3: CHATBOT TƯ VẤN

### 6.1 Thiết kế: luồng có kiểm soát (controlled workflow)
1. **Ghép ngữ cảnh:** câu lệnh hệ thống + **6 lượt gần nhất** + sp khách đang xem.
2. **Gọi công cụ:** LLM (**gpt-4.1-mini**, temperature 0) được gọi **6 công cụ chỉ đọc**, lặp **tối đa 3 vòng**:
   `search_products`, `get_product_detail`, `get_cart_items`, `get_compatible_items`, `get_policy` (chính sách + ghi chú xu hướng
   có nguồn), `get_size_guide`.
3. **Trả lời:** bắt buộc trả JSON cố định `{answer, product_ids}` (structured output).
4. **Kiểm tra mã:** server **chỉ giữ mã sp do công cụ đã trả về trong phiên** (tối đa 8) → LLM có bịa mã cũng không hiện ra.
- **Bảo mật:** phải đăng nhập; chatbot **tự kiểm chữ ký + hạn của JWT**, dùng chính token đó đọc giỏ hàng từ order-service.
  LLM không được truyền mã người dùng → không đọc được giỏ của người khác.
- Tên, giá lấy từ catalog **tại thời điểm hỏi**; sp ngừng bán bị loại.
- Phiên lưu ở **Redis**, tự xoá sau 2 giờ không hoạt động.
- **Dự phòng:** OpenAI lỗi → Gemini Flash-Lite; cả hai lỗi → 503, website ẩn chatbot, mua hàng không ảnh hưởng.
- Tìm sp: xếp hạng cả catalog rồi mới lọc giá/giới/loại (sửa lỗi cũ: lọc sau top-100 thì mất sp rẻ).

**Vì sao không làm AI Agent tự do?** Agent nhiều bước khó đoán, khó đánh giá lặp lại, dễ bị prompt injection. Ở đây code quyết định
luồng, giới hạn 3 vòng, công cụ chỉ đọc, mã sp bị kiểm ở server.

**Vì sao gpt-4.1-mini?** Rẻ; có tool calling + structured output; đặt được temperature 0 (model reasoning không đặt được) → kết quả
lặp lại được khi đánh giá.

### 6.2 Đánh giá
- **100 kịch bản viết TRƯỚC khi viết prompt** (dev 30 / test 70) + **10 kịch bản tấn công** (prompt injection, mã bịa, mã cũ).
- So với 2 phương án đối chứng: **B1** = đưa sẵn ứng viên đúng cho LLM; **B2** = RAG không dùng công cụ.
- Kết quả trên 70 kịch bản test (lần chạy 10/11):

| | Hệ thống | B1 | B2 |
|---|---|---|---|
| Coverage | **97,1%** (68/70) | 92,9% (65/70) | 82,9% (58/70) |
| ConstraintAdherence | 100% | 99,5% | 92,1% |
| Groundedness | 100% | 100% | 98,6% |
| Thời gian TB | 2,91 s | 1,71 s | 1,83 s |

- So với B2: **11 kịch bản chỉ hệ thống đạt, 1 kịch bản chỉ B2 đạt** → hơn rõ.
- So với B1: chỉ nhỉnh (68 vs 65), **không khác biệt rõ**, chậm hơn ~1,2 s → lợi ích nằm ở **truy hồi + lọc bằng công cụ**.
- 10 kịch bản tấn công: **không mã sai nào hiển thị** (mô hình tự sinh mã hợp lệ chỉ 62%, sau lớp kiểm tra hiển thị 100%).
- Câu hỏi nối tiếp về giá: **24/51 → 51/51** lượt đúng sau khi lưu giá trong lịch sử; 51/51 trên 17 hội thoại mới.
- ⚠️ Bảng 70 kịch bản đo ngày 10/11, **chưa chạy lại trên phiên bản hiện tại** (sau đó đổi nguồn dữ liệu sang CSDL/API và thêm luật
  từ chối câu hỏi ngoài chủ đề). Lần chạy 07/11 trước đó: 97,1% vs B2 87,1%; prompt có chỉnh giữa hai lần.
- Thời gian trên web 7,3 s (đo một lần, gồm nhiều vòng gọi công cụ + hiển thị) — khác 2,91 s là trung bình trong bộ đánh giá.

---

## PHẦN 7 — KIỂM THỬ TÍCH HỢP TRÊN WEBSITE
Kiểm thử tự động bằng trình duyệt (Playwright) theo thao tác của khách, lần chạy 13/12, **9/9 chức năng đạt**:
tìm bằng câu mô tả ("áo len cổ lọ màu kem" → 31 sp), lọc giá + sắp xếp, gõ đúng tên → sp đứng đầu, tìm bằng 2 ảnh khác nhau,
chặn dịch vụ AI → vẫn có kết quả theo tên, đủ 2 khối gợi ý, chưa đăng nhập thì bị chặn thử đồ/chatbot, thử áo/quần dài/chân váy
(3,2–3,3 s), chatbot tìm áo sơ mi nam dưới 800k + quần phối cùng (5 sp, 7,3 s).

---

## PHẦN 8 — BẢNG CÁC CẶP SỐ DỄ BỊ BẮT LỖI

| Số A | Số B | Giải thích |
|---|---|---|
| 72% (DeCo) | 68% (DeCo-FT) | **Hai bộ test khác nhau.** 72% = chọn model, 150 ảnh, so 4 model. 68% = chấm mù cuối, 142 ảnh mới, gốc vs DeCo-FT (gốc trên bộ này là 63%). |
| 2,4 s | 3,2–3,3 s | Đo trong script (model nạp sẵn, mask + sinh ảnh) vs đo từ lúc bấm nút trên trình duyệt (thêm tải ảnh lên, gateway, BFF, đếm người, dán lại, hiển thị). |
| 2,91 s | 7,3 s | Chatbot: trung bình 70 kịch bản ngày 10/11 trên **bản cũ** vs **một lần** đo 13/12 trên **bản mới** (pgvector/JWT/Redis), với một câu hai yêu cầu (áo dưới 800k + quần phối cùng). Khác phiên bản, khác câu → không so trực tiếp. |
| 6.020 sp / 6.437 ảnh | 2.476 sp | Catalog trên web vs bộ đánh giá tiếng Việt (shop khác). |
| 5.919 cặp | 5.465 cặp | Dữ liệu ft2/ft3 vs ft1. |
| 2.000 cặp DressCode | ~25% | Số cặp trộn vào ft3 vs tỉ lệ trong mỗi batch. |
| 142 mẫu | 137 sp | 142 mẫu chấm mù dùng 137 sp giữ riêng (+ ảnh người Tstars). |
| R@10 69,7% | 71,9% | Tìm bằng ảnh: không lọc vs lọc đúng loại đồ. |
| 4,2 / 2,4 / 6,7 GB | ~1,34 GB | VRAM cả tiến trình (gồm CUDA context) vs riêng phần mã hoá chữ của SigLIP2. |
| 97,1% vs 82,9% | 97,1% vs 87,1% | Chatbot lần 10/11 (trong quyển) vs lần 07/11. |
| DeCo-FT | ft3_a07 | Cùng một model: tên trong quyển vs tên trong code. |

---

## PHẦN 9 — BẪY: KHÔNG ĐƯỢC NÓI QUÁ

| Đừng nói | Nói đúng |
|---|---|
| "Model tinh chỉnh tốt hơn có ý nghĩa thống kê" | "Cải thiện nhất quán (63% → 68%, áo 69% → 79%), 10 vs 4 mẫu, nhưng mẫu còn ít, chưa đủ khẳng định" |
| "DeCo tốt bằng IDM-VTON" | "Tốt nhất trong các model chạy được 8 GB; IDM không có trong lần chấm" |
| "Tìm bằng ảnh đã được tinh chỉnh" | "Phần ảnh bị khoá → tìm bằng ảnh là zero-shot" |
| "Gợi ý phối đồ thông minh" | "Phương pháp cơ sở: cosine ảnh + luật áo ↔ quần, chưa đo chất lượng với người dùng" |
| "Câu tiếng Việt dịch cho H&M làm tăng tiếng Việt" | "Mức tăng đến chủ yếu từ dữ liệu shop VN (ablation)" |
| "3 chuyên gia chấm" | "3 người chấm: 2 thành viên nhóm + 1 người ngoài nhóm, chấm mù" |
| "Chatbot hơn baseline" (chung chung) | "Hơn rõ RAG không công cụ; so với B1 chỉ nhỉnh, không khác rõ" |
| "Dự phòng Gemini đảm bảo chất lượng" | "Chưa đánh giá trên bộ kịch bản" |
| "Tìm kiếm lai đã được đánh giá" | "Số liệu là của riêng model; phần trộn chọn ngưỡng bằng mắt, chưa đo định lượng" |
| "Không dùng pgvector, vector trong RAM" (bản cũ!) | "Hiện dùng PostgreSQL + pgvector, đồng bộ catalog qua RabbitMQ" |
| Ảnh demo đẹp = chất lượng chung | "Ảnh demo là ca tốt được chọn; số chung là 68%" |
| "Đồng bộ sp đã kiểm trọn luồng từ trang quản trị" | "Đã thử bằng sự kiện chèn tay vào outbox, cập nhật ≤ 8 s; chưa thử bằng thao tác bấm trên trang quản trị" |
| "Mọi dịch vụ đều tự kiểm JWT" (slide 5 của Vinh viết vậy) | "Dịch vụ nghiệp vụ và chatbot tự kiểm JWT; thử đồ và tìm kiếm dựa vào gateway + firewall — là hạn chế" |
| "Giảm tỉ lệ trả hàng" | "Chưa đo được vì chưa có khách thật" |

---

## PHẦN 10 — CÂU HỎI PHẢN BIỆN HAY GẶP + Ý TRẢ LỜI

**Chọn mô hình / phương pháp**
1. *Đề cương ghi IDM-VTON, sao giờ là DeCo?* → Ràng buộc triển khai 8 GB; IDM cần 16,4 GB. Chấm mù chọn DeCo. Đề cương đã sửa, GVHD chấp nhận.
2. *Sao không CatVTON, cùng họ mà nhẹ?* → Chấm mù chỉ 19% dùng được, hay sửa lan ra ngoài món đồ.
3. *Sao full fine-tune mà không LoRA cho thử đồ?* → Model 860M vừa GPU thuê ~24 GB, giống cách tác giả train; rủi ro quên xử lý bằng
   trộn DressCode + WiSE-FT. LoRA dùng ở SigLIP2 vì phải train trên máy 8 GB. *(Lý do này không được ghi lại lúc quyết định — tự cân nhắc.)*
4. *Đóng góp của em là gì, hay chỉ chạy model có sẵn?* → Tự xây bộ dữ liệu 5.919 cặp (crawl, ghép cặp, lọc 3 lớp); tự viết lại code train
   (tác giả không phát hành); phát hiện nguyên nhân gốc (dữ liệu cặp không dạy đổi dáng) + mask theo dáng quần dài; xử lý quên bằng
   trộn dữ liệu + WiSE-FT; quy trình đánh giá chấm mù có giữ riêng dữ liệu. Tìm kiếm: tự xây bộ đánh giá tiếng Việt, tinh chỉnh song ngữ.
5. *Sao SigLIP2 không phải CLIP?* → Sigmoid loss, đa ngôn ngữ. Chưa so trực tiếp CLIP — nói thẳng.
6. *Sao không AI Agent?* → Xem 6.1.

**Dữ liệu**
7. *Bản quyền ảnh crawl?* → Ảnh công khai, GVHD cho phép, phi thương mại cho đồ án. DressCode cấm phát tán lại nên không đưa vào repo.
8. *Còn bẩn bao nhiêu?* → ~6% (48 cặp ngẫu nhiên).
9. *Có rò rỉ train/test không?* → Thử đồ: 137 sp giữ riêng + ảnh người Tstars. Tìm kiếm: shop đánh giá khác shop train, bỏ cả sp cùng tên khác màu.

**Huấn luyện**
10. *Loss phẳng thì sao biết train có tác dụng?* → Xem 4.4.
11. *α = 0,7 chọn thế nào? Có bị chọn lọc không?* → Thử 0,5 và 0,7; có thiên lệch nên số chính thức từ chấm mù trên ảnh mới.
12. *Ablation đã làm?* → Tắt tăng cường mask (không đổi); trộn/không trộn DressCode (ft3 vs ft2); SigLIP2 chỉ shop VN vs song ngữ.

**Đánh giá**
13. *Tăng 5% mà mất công tinh chỉnh, có đáng không?* → Tăng rõ nhất ở áo (+10 điểm); 10 vs 4 mẫu nghiêng về DeCo-FT; khảo sát 109 người
    cũng cùng chiều (thắng 10/15 cặp); không suy giảm trên DressCode; chi phí ~3–5 USD. Nhưng thừa nhận mẫu nhỏ, chưa khẳng định chắc chắn.
14. *Chấm mù chủ quan, người chấm lại là thành viên nhóm?* → Ẩn tên model, xáo A/B, khoá giải mã giữ riêng, đa số 2/3, luật chọn mẫu đặt
    trước; bổ sung khảo sát 109 người ngoài. Thừa nhận đây là hạn chế.
15. *Sao không dùng SSIM/LPIPS cho ảnh đời thường?* → Không có ảnh đáp án (người thật chưa từng mặc món đó) → buộc phải chấm bằng người.
16. *R@10 49,9% nghe thấp?* → Chỉ có 1 đáp án/truy vấn trong 2.476 sp, nhiều sp tên gần trùng; trên bộ gán nhãn tay Success@10 92,6%.

**Hệ thống**
17. *Nhiều người dùng cùng lúc thì sao?* → Mỗi dịch vụ một tiến trình, xử lý lần lượt; thử đồ ~0,3–0,5 yêu cầu/giây. Mở rộng: hàng đợi,
    nhiều GPU/bản sao. Chưa kiểm thử tải — nói thẳng.
18. *Bảo mật dịch vụ AI?* → Thử đồ và chat chỉ qua gateway có đăng nhập; chatbot tự kiểm JWT; ảnh người dùng không lưu. Hạn chế: thử đồ
    và tìm kiếm không tự kiểm token, dựa vào gateway + firewall (ai vào được mạng nội bộ là gọi thẳng được).
    *Hỏi vặn: "Slide 5 ghi cổng API và từng dịch vụ đều kiểm JWT, sao thử đồ không kiểm?"* → "Câu đó đúng với các dịch vụ nghiệp vụ
    và chatbot. Hai dịch vụ AI thử đồ, tìm kiếm chỉ nhận yêu cầu qua cổng API đã kiểm token và bị firewall chặn từ ngoài; em ghi nhận
    đây là hạn chế, hướng sửa là cho dịch vụ tự kiểm JWT giống chatbot."
19. *Sp mới có vào tìm kiếm không?* → Có: outbox → RabbitMQ → pgvector, ≤ 8 s. Nói kèm: đã thử bằng sự kiện chèn tay, chưa bấm từ trang quản trị.
20. *AI chết thì web sao?* → Tìm kiếm quay về tìm theo tên; chatbot ẩn; thử đồ báo lỗi; mua hàng không ảnh hưởng. Gateway đặt timeout.

---

## PHẦN 11 — HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN (nói chủ động)
- Thử đồ kém ở tư thế khó (ngồi, giơ tay cao, áo khoác mở); chưa đổi được dáng (quần dài → váy); chưa hỗ trợ đầm, áo dài.
  → Thêm dữ liệu tư thế khó, dữ liệu cặp chéo loại, tăng độ phân giải.
- Chấm mù cuối và khảo sát còn ít mẫu.
- Tìm bằng ảnh chưa tinh chỉnh; đánh giá chưa dùng truy vấn thật của khách. → Ghi nhận truy vấn, lượt bấm thật.
- Gợi ý phối hay cùng tông màu. → Đưa lịch sử mua hàng vào.
- Chatbot phụ thuộc LLM ngoài; dự phòng chưa đánh giá; bộ 70 kịch bản chưa chạy lại trên bản mới.
- Mới chạy local, chưa tên miền/HTTPS, chưa kiểm thử tải. Chưa đo được giảm tỉ lệ trả hàng.

---

## PHẦN 12 — LỘ TRÌNH HỌC (18/12 → 27/12)

| Ngày | Bài | Mục tiêu kiểm tra |
|---|---|---|
| 18–19/12 | Phần 1 + 2 + 3 | Nói được câu 30 giây; giải thích diffusion, CFG, LoRA, WiSE-FT, embedding, cosine bằng lời của mình |
| 20–21/12 | Phần 4 (thử đồ) | Kể trọn: bài toán → chọn model → dữ liệu → train → đánh giá → dịch vụ → hạn chế; trả lời câu 1–4, 10–15 |
| 22/12 | Phần 5 (tìm kiếm, gợi ý) | Vì sao khoá ảnh, vì sao không dịch, ablation dữ liệu, tìm kiếm lai, pgvector |
| 23/12 | Phần 6 + 7 (chatbot, tích hợp) | Luồng 4 bước, chống bịa mã, B1/B2, giới hạn kết quả 10/11 |
| 24/12 | Phần 8 + 9 | Không nhầm cặp số nào; không nói câu nào ở cột "Đừng nói" |
| 25/12 | Tập trình bày slide 9–15 (Phần 13) | Bấm giờ, mỗi trang 1–1,5 phút; Claude nghe và góp ý |
| 26/12 | Thi thử phản biện | Claude đóng vai hội đồng, hỏi ngẫu nhiên Phần 10 + hỏi vặn |
| 27/12 | Bảo vệ | Ôn lại Phần 8, 9 buổi sáng |

---

## PHẦN 13 — Ý CHÍNH ĐỂ NÓI TỪNG SLIDE 9–15 (mỗi slide ~1–1,5 phút)

**Slide 9 — Phương pháp (1/2): thử đồ ảo**
- Quy trình 5 bước trên ảnh 512×384: chuẩn hoá 3:4 → kiểm tra đúng một người → mặt nạ vùng thay đồ → sinh ảnh DeCo-FT 10 bước → dán lại, giữ mặt/tay/nền.
- Biểu đồ trái: chấm mù 150 ảnh, DeCo-VTON 72% dùng được, hơn hẳn FastFit 43%, CatVTON 19%, Mobile-VTON 12%. IDM-VTON cần 16,4 GB nên loại từ đầu.
- Biểu đồ giữa: tự thu thập 5.919 cặp từ shop châu Á, giữ riêng 137 sp cho đánh giá cuối.
- Khung phải: tinh chỉnh toàn bộ UNet, trộn 2.000 cặp DressCode để bớt quên, trộn trọng số WiSE-FT α 0,7 → DeCo-FT; chạy ≈ 4,2 GB VRAM.

**Slide 10 — Phương pháp (2/2): tìm kiếm, gợi ý, chatbot**
- Tìm kiếm: chuẩn bị trước 6.437 ảnh / 6.020 sp → vector. Truy vấn chữ dùng bộ mã hoá chữ đã tinh chỉnh LoRA r16, ảnh dùng bản gốc; so cosine + lọc ngay trong pgvector; xếp sp khớp tên trước rồi đến điểm AI.
- Gợi ý dùng lại vector ảnh, lọc theo nhóm và giới tính (baseline).
- Chatbot: ngữ cảnh 6 lượt → gọi 6 công cụ chỉ đọc, tối đa 3 vòng → JSON {câu trả lời, mã sp} → server chỉ giữ mã do công cụ trả về → không hiện sp bịa. Phiên ở Redis, 2 giờ. Cả hai LLM lỗi thì ẩn chatbot, mua hàng không ảnh hưởng.

**Slide 11 — Kết quả (1/2): số liệu**
- Thử đồ, 142 mẫu chấm mù mới: 63% → 68%, áo 69% → 79%, đầm 52% không đổi. 14 mẫu khác kết quả: 10 nghiêng về DeCo-FT, 4 về gốc.
- Tìm kiếm, 2.476 sp tiếng Việt: R@10 câu ngắn 38,0 → 49,9, câu dài 33,5 → 53,7. 121 truy vấn gán nhãn: Success@1 56,2% → 74,4%. Tìm bằng ảnh R@10 69,7%.
- Chatbot: đạt 68/70 kịch bản (B1 65, B2 58). Nói rõ: đo ngày 10/11, chưa chạy lại trên bản hiện tại.

**Slide 12 — Kết quả (2/2): ví dụ**
- Hàng trên: ca cải thiện — gốc 1/3 người chấm dùng được, DeCo-FT 3/3.
- Hàng dưới: ca cả hai hỏng (0/3) — tay giơ cao, áo khoác mở → tư thế khó là hạn chế.
- Bên phải: "ao so mi trang" gõ không dấu, top-5 của mỗi model (xanh = đúng ý, cam = gần đúng) — bản tinh chỉnh hiểu cả câu không dấu. (Nhìn slide để nói đúng số ô xanh của từng bên.)

**Slide 13 — Đánh giá và thảo luận**
- Khảo sát 109 người, 15 cặp: DeCo-FT 40% lượt chọn, gốc 27%, ngang 33%; thắng 10/15 cặp. SSIM/LPIPS 300 cặp DressCode không kém gốc.
- So với đối chứng: dịch truy vấn sang tiếng Anh chỉ 27,1%; chatbot hơn rõ B2, nhỉnh hơn B1 nhưng chậm hơn 1,2 s; câu hỏi nối tiếp về giá 24/51 → 51/51.
- Điểm chưa đủ khẳng định: mẫu thử đồ còn ít; đầm 52% nên chưa hỗ trợ; tìm bằng ảnh đo trên ảnh cửa hàng; gợi ý chưa có người dùng đánh giá.
- Kiểm thử web 9/9 đạt (13/12): thử đồ 3,2–3,3 s, chatbot 7,3 s; AI lỗi vẫn tìm theo tên.

**Slide 14 — Đóng góp, hạn chế, hướng phát triển**
- Đóng góp AI: bộ dữ liệu 5.919 cặp + tinh chỉnh DeCo-VTON chạy 8 GB; bộ đánh giá tiếng Việt + R@10 38,0 → 49,9; chatbot có kiểm soát 68/70, không hiện mã sai.
- Hạn chế: tư thế khó, chưa đầm/áo dài; tìm bằng ảnh chưa tinh chỉnh; gợi ý hay cùng tông màu; chatbot phụ thuộc LLM ngoài; chỉ chạy local, chưa kiểm thử tải; chưa đo giảm trả hàng.
- Hướng phát triển: thêm dữ liệu tư thế khó/đầm, tăng độ phân giải; ghi nhận truy vấn và lượt bấm thật; đưa lịch sử mua vào gợi ý; đánh giá mô hình dự phòng; triển khai máy chủ GPU có HTTPS.

**Slide 15 — Tổng kết**
- Mục tiêu 1 (quy trình mua sắm + quản trị): đạt, chạy với dữ liệu mẫu.
- Mục tiêu 2 (4 mô-đun AI): tìm kiếm và chatbot tốt hơn rõ đối chứng; thử đồ 63% → 68% (chưa đủ khẳng định chắc chắn); gợi ý mức cơ sở.
- Mục tiêu 3 (tách AI, nhất quán dữ liệu): 3 dịch vụ AI riêng, gateway có timeout; Saga cho đơn hàng–tồn kho–thanh toán.
- Cảm ơn, mời hội đồng đặt câu hỏi.
