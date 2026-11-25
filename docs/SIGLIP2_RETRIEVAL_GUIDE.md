# Tìm kiếm thời trang song ngữ bằng SigLIP2 — Giáo trình tự học

## Cách dùng tài liệu này

Tài liệu giải thích **đóng góp AI thứ hai** của đồ án: người dùng gõ chữ (tiếng Việt hoặc tiếng Anh), web trả về ảnh sản phẩm
phù hợp. Thứ tự đi từ nền tảng đến chi tiết: bài toán → biểu diễn bằng vector → SigLIP2 → hàm loss → cách fine-tune → dữ liệu
→ đánh giá → kết quả → triển khai → cách bảo vệ trước hội đồng.

Mục tiêu: đọc xong, đại ca tự giải thích được **vì sao** làm từng bước, chứ không chỉ "đã làm gì". Mỗi bài có câu hỏi tự kiểm
tra ở cuối; viết câu trả lời ra giấy trước khi đọc bài sau.

Số liệu và quyết định mới nhất luôn nằm ở `PROJECT_STATUS.md` mục 43–44. Code: `scripts/README.md` mục D.

---

## Bài 1. Bài toán: tìm ảnh bằng chữ

### 1.1. Người dùng thật cần gì

Trên web bán quần áo, người dùng gõ "quần ống rộng nữ màu be" và muốn thấy đúng những chiếc quần như vậy. Cách truyền thống là
**tìm theo từ khoá**: so chữ người dùng gõ với tên sản phẩm. Cách này có ba điểm yếu:

1. **Tên sản phẩm không mô tả hết ảnh.** Shop đặt tên "Quần Âu Nam Slim Fit" — không có màu, không có chất liệu. Người gõ
   "quần tây màu xám" sẽ không khớp dù sản phẩm đúng là quần tây xám.
2. **Từ đồng nghĩa và ngôn ngữ khác nhau.** "Quần tây" = "quần âu" = "trousers"; "đầm" = "váy liền"; catalog của web có nhiều
   sản phẩm Hàn Quốc tên tiếng Hàn — tìm từ khoá tiếng Việt không bao giờ khớp.
3. **Không hiểu hình ảnh.** "Kẻ sọc", "hoa nhí", "xếp ly" là đặc điểm nhìn thấy được, thường không có trong tên.

### 1.2. Ý tưởng: so chữ với ẢNH, không so chữ với chữ

Thay vì so chữ người dùng với tên sản phẩm, ta dùng một model **hiểu cả ảnh lẫn chữ**, đưa cả hai về cùng một "không gian ý
nghĩa", rồi so trực tiếp chữ với ảnh. Khi đó sản phẩm có tên tiếng Hàn, hay tên không nhắc màu, vẫn tìm được — vì model nhìn
vào ảnh.

Đây gọi là **cross-modal retrieval** (tìm kiếm xuyên phương thức), cụ thể là **text → image retrieval**.

### Câu hỏi tự kiểm tra
1. Nêu một ví dụ cụ thể trong catalog của đồ án mà tìm theo từ khoá chắc chắn thất bại nhưng tìm theo ảnh vẫn thành công.
2. Vì sao "so chữ với ảnh" lại giúp được với sản phẩm tên tiếng Hàn?

---

## Bài 2. Embedding: biến ảnh và chữ thành vector

### 2.1. Embedding là gì

Một **embedding** là một dãy số (vector) đại diện cho ý nghĩa của một đầu vào. Model so400m của đồ án biến:

- một ảnh → vector 1.152 số,
- một câu chữ → vector 1.152 số.

Yêu cầu quan trọng: **ảnh và câu cùng ý nghĩa phải cho hai vector gần nhau**, khác ý nghĩa thì xa nhau. Ảnh chiếc quần jean xanh
và câu "quần jean xanh nhạt" phải gần; ảnh chiếc đầm hoa và câu đó phải xa.

### 2.2. Đo "gần" bằng cosine similarity

Hai vector được **chuẩn hoá** về độ dài 1 (chia cho độ dài của chính nó). Khi đó độ giống nhau = **tích vô hướng** (nhân từng
cặp số rồi cộng lại), gọi là **cosine similarity**, nằm trong khoảng [−1, 1]. Càng gần 1 càng giống.

Vì sao chuẩn hoá? Để độ giống chỉ phụ thuộc **hướng** của vector (ý nghĩa), không phụ thuộc độ dài (thường phản ánh những thứ
không liên quan, ví dụ ảnh sáng hay tối).

### 2.3. Tìm kiếm = xếp hạng theo cosine

Quy trình tìm kiếm trên web:

1. **Làm trước, một lần (offline):** biến toàn bộ ảnh sản phẩm trong catalog thành vector, lưu lại. Catalog 10.201 ảnh → ma trận
   10.201 × 1.152.
2. **Mỗi lần người dùng gõ (online):** biến câu truy vấn thành 1 vector, nhân với ma trận trên → 10.201 điểm giống nhau → lấy
   K điểm cao nhất → trả về K sản phẩm.

Bước 2 chỉ mã hoá **một câu chữ** và một phép nhân ma trận — vì vậy rất nhanh (khoảng 14 ms trên GPU) dù ảnh thì nặng.

### Câu hỏi tự kiểm tra
1. Vì sao không cần mã hoá lại ảnh catalog mỗi lần người dùng tìm kiếm?
2. Nếu không chuẩn hoá vector, điều gì có thể làm sai thứ hạng?
3. Với catalog 10.201 ảnh, mỗi truy vấn cần bao nhiêu phép so sánh? Có cần thư viện tìm kiếm gần đúng (FAISS) không? Vì sao?

---

## Bài 3. Từ CLIP đến SigLIP đến SigLIP2

### 3.1. Kiến trúc "hai tháp" (dual encoder)

Cả CLIP, SigLIP và SigLIP2 đều có **hai bộ mã hoá độc lập**:

- **Tháp ảnh (vision encoder):** một Vision Transformer (ViT). Ảnh được cắt thành các ô vuông nhỏ (patch), mỗi ô biến thành một
  vector, các vector "trao đổi thông tin" qua nhiều lớp attention, cuối cùng gộp thành 1 vector cho cả ảnh.
- **Tháp chữ (text encoder):** một Transformer xử lý chuỗi token của câu, cuối cùng gộp thành 1 vector cho cả câu.

Hai tháp **không nhìn thấy nhau** khi mã hoá. Đây chính là điều cho phép mã hoá ảnh trước (bài 2.3). Ngược lại, các model kiểu
"cross-encoder" cho ảnh và chữ nhìn nhau thì chính xác hơn nhưng phải chạy lại cho **từng cặp** (truy vấn, ảnh) — 10.201 lần
mỗi lần tìm, quá chậm cho web.

### 3.2. Hai cỡ model đồ án đã thử

| | base-patch16-256 | so400m-patch14-384 |
|---|---|---|
| Ảnh vào | 256×256, patch 16 → 16×16 = 256 ô | 384×384, patch 14 → 27×27 = 729 ô |
| Chiều vector | 768 | 1.152 |
| Số lớp mỗi tháp | 12 | 27 |
| Từ điển (tokenizer) | 256.000 token, đa ngôn ngữ | như bên trái |
| Độ dài câu tối đa | 64 token | 64 token |

"so400m" = "shape-optimized, ~400M tham số" (ở tháp ảnh): kích thước các lớp được chọn tối ưu theo luật mở rộng (scaling law),
không phải tăng đều mọi chiều.

Từ điển 256k token đa ngôn ngữ là lý do SigLIP2 **đã hiểu tiếng Việt ở mức nào đó ngay khi chưa train** (zero-shot). CLIP gốc
chủ yếu tiếng Anh nên không có điểm này.

### 3.3. CLIP học như thế nào (softmax contrastive loss)

CLIP (Radford và cộng sự, 2021) học từ hàng trăm triệu cặp (ảnh, chú thích) trên mạng. Mỗi bước lấy một batch N cặp, tính ma trận
giống nhau N × N. Đường chéo là cặp đúng; còn lại là cặp sai. Loss **softmax** ép: trong mỗi hàng, cặp đúng phải có xác suất cao
nhất **so với tất cả** cặp còn lại trong hàng đó (giống bài toán phân loại N lớp).

Hệ quả: mỗi phần tử phụ thuộc vào **toàn bộ batch** (phải chuẩn hoá qua cả hàng/cột). Batch càng lớn càng tốt và càng tốn bộ nhớ;
CLIP gốc dùng batch 32.768.

### 3.4. SigLIP thay softmax bằng sigmoid

SigLIP (Zhai và cộng sự, 2023) coi **mỗi ô** trong ma trận N × N là một bài toán **nhị phân độc lập**: "cặp này đúng hay sai?".

Với ảnh i và câu j:
- `z_ij = +1` nếu là cặp đúng, `−1` nếu sai.
- `logit_ij = t · cos(ảnh_i, câu_j) + b` — `t` (nhiệt độ, khởi tạo 10) và `b` (độ lệch, khởi tạo −10) là hai tham số học được.
- Loss = trung bình của `−log σ(z_ij · logit_ij)` trên mọi ô, với σ là hàm sigmoid.

Ý nghĩa trực giác:
- Cặp đúng: muốn `logit` lớn dương → σ gần 1 → loss gần 0.
- Cặp sai: muốn `logit` âm → σ(−logit) gần 1 → loss gần 0.
- `b = −10` lúc đầu nói rằng "mặc định một cặp là SAI" — hợp lý, vì trong batch N cặp chỉ có N ô đúng trên N² ô.

Vì sao điều này quan trọng cho đồ án:
- **Không cần chuẩn hoá qua cả batch** → tính được theo từng khối, ít bộ nhớ.
- **Hoạt động tốt với batch nhỏ.** Bài báo SigLIP cho thấy sigmoid vượt softmax rõ nhất ở batch nhỏ. Đồ án train trên laptop
  8 GB với batch 128–256 — đúng vùng mà sigmoid có lợi.
- **Dễ xử lý "nhiều cặp đúng".** Nếu trong batch có hai ảnh cùng một sản phẩm (khác màu, khác góc), ta chỉ cần đánh dấu ô đó là
  `+1`. Với softmax, "nhiều đáp án đúng trong một hàng" khó xử lý hơn nhiều. Đồ án dùng đúng điểm này (bài 5.4).

### 3.5. SigLIP2 thêm gì

SigLIP2 (Tschannen và cộng sự, 2025) giữ nguyên kiến trúc hai tháp và loss sigmoid, thêm vào quá trình **pre-train**:
- dữ liệu **đa ngôn ngữ** ngay trong mô hình chính (khoảng 90% tiếng Anh, 10% ngôn ngữ khác), có bước giảm thiên lệch;
- các loss phụ giúp tháp ảnh hiểu **chi tiết cục bộ** tốt hơn (sinh chú thích, tự chưng cất, dự đoán vùng bị che);
- tokenizer đa ngôn ngữ 256k token.

Đồ án **không** pre-train lại — chỉ dùng trọng số Google đã công bố và fine-tune nhẹ phần chữ.

### Câu hỏi tự kiểm tra
1. Vì sao kiến trúc hai tháp phù hợp cho web hơn cross-encoder? Đánh đổi là gì?
2. Giải thích bằng lời: tại sao `b` khởi tạo bằng −10 lại hợp lý?
3. Nêu hai lý do loss sigmoid hợp với điều kiện train của đồ án hơn loss softmax.
4. Nếu trong một batch có 3 ảnh cùng sản phẩm, ma trận nhãn `z` trông như thế nào ở các hàng/cột đó?

---

## Bài 4. Vì sao phải fine-tune, và fine-tune phần nào

### 4.1. Đo trước khi làm: khoảng cách nằm ở đâu

Trước khi train, đồ án đo model **chưa train** (zero-shot):

| | R@10 (bài 7) |
|---|---|
| H&M, truy vấn tiếng Anh (bộ pilot tháng 9) | 77–82% |
| Shop VN, truy vấn tiếng Việt — tên ngắn | 36–38% |

Khoảng cách rất lớn. Giả thuyết đầu tiên: "do tiếng Việt". Để kiểm tra, đồ án làm **Bước 0**: dịch truy vấn tiếng Việt sang tiếng
Anh bằng máy (VinAI Translate) rồi mới tìm. Nếu tiếng Việt là nút thắt, điểm phải tăng mạnh.

Kết quả (so400m): tên ngắn **giảm** 37,9 → 27,1; tên + mô tả tăng 33,4 → 38,0.

→ Kết luận: tiếng Việt **không phải** nút thắt duy nhất. Nút thắt lớn là **cách shop VN đặt tên**: "Áo Khoác Nam Regular Fit",
"Quần Âu Nam Slim Fit" — tên ngắn, gần trùng nhau, nhiều chữ Anh lai, không có màu. Dịch sang tiếng Anh còn làm mất chữ gốc
(tên riêng, thuật ngữ) nên tệ hơn. Vì vậy cần **dạy model cách shop VN viết**, chứ không chỉ dịch.

Đây là ví dụ điển hình của nguyên tắc: **đo nguyên nhân trước, rồi mới chọn cách chữa**. Nếu đi thẳng theo kế hoạch cũ (train trên
H&M tiếng Anh), đồ án đã chữa sai bệnh — và thí nghiệm đối chứng sau này xác nhận điều đó (bài 8).

### 4.2. Khoá tháp ảnh, chỉ dạy tháp chữ (kiểu LiT)

**LiT — Locked-image Tuning** (Zhai và cộng sự, 2022): giữ nguyên (khoá) tháp ảnh đã pre-train, chỉ train tháp chữ để "học đọc"
cho khớp với cách tháp ảnh đã nhìn. Bài báo cho thấy khoá ảnh thường **tốt hơn** train cả hai khi dữ liệu fine-tune ít, vì tháp
ảnh pre-train trên hàng tỉ ảnh đã rất tốt — train lại trên vài chục nghìn ảnh dễ làm nó tệ đi.

Đồ án chọn cách này vì bốn lý do:

1. **Đúng chỗ đau:** bài 4.1 cho thấy vấn đề nằm ở phía chữ (cách đặt tên), còn ảnh quần áo thì model đã nhìn tốt.
2. **Rẻ:** ảnh không đổi → mã hoá ảnh **một lần**, lưu cache (~77 MB cho 32k ảnh với so400m). Mỗi bước train chỉ chạy tháp chữ →
   train trên laptop 8 GB, 30–60 phút một lần, **không tốn tiền thuê GPU**.
3. **Batch lớn hơn:** không phải giữ ảnh và activation của tháp ảnh trong VRAM → batch 128–256 vừa 8 GB (sigmoid loss cần nhiều
   cặp sai trong batch).
4. **Lợi cho triển khai:** vector ảnh của catalog giống hệt model gốc. Đổi model chữ mới → **không phải** mã hoá lại catalog.

### 4.3. LoRA: chỉ học một "phần chỉnh nhỏ"

Ngay cả tháp chữ của so400m cũng lớn: train toàn bộ tốn rất nhiều VRAM cho trọng số + gradient + trạng thái optimizer (Adam giữ
2 số cho mỗi tham số). **LoRA** (Hu và cộng sự, 2021) giải quyết:

- Một ma trận trọng số W (ví dụ 1.152 × 1.152) được **giữ nguyên**.
- Thêm vào bên cạnh hai ma trận nhỏ: A (r × 1.152) và B (1.152 × r), với r = 16.
- Trọng số dùng thật: `W + (α/r) · B·A`. Chỉ A và B được học. B khởi tạo bằng 0 → lúc đầu model **giống hệt** model gốc.

Ý tưởng: phần cần thay đổi khi fine-tune có "hạng thấp" — chỉ vài hướng thay đổi chính, không cần sửa tự do cả ma trận.

Trong đồ án: LoRA gắn vào q/k/v/out (attention) và fc1/fc2 (MLP) của **mọi lớp tháp chữ**; r = 16, α = 32, dropout 0,1.
Số tham số học: **8,7 triệu** (so400m) / 2,65 triệu (base) — khoảng **1%** tổng số tham số của model (~1,1 tỉ với so400m).
Embedding từ vựng 256k token **không** train (giữ kiến thức đa ngôn ngữ gốc).

Sau khi train, B·A được **gộp vào** W (`merge`) → model cuối cùng có kiến trúc y hệt model gốc, không chậm hơn khi chạy.

### 4.4. Các chi tiết train khác (và lý do)

| Thiết lập | Giá trị | Lý do |
|---|---|---|
| Optimizer | AdamW, lr 2e-4, weight decay 0,01 | lr chuẩn cho LoRA (cao hơn full fine-tune vì ít tham số) |
| Lịch lr | OneCycle, 5% đầu tăng dần | tránh "sốc" lúc đầu làm hỏng kiến thức gốc |
| Batch | 256 (base) / 128 (so400m) | so400m batch 256 tràn 8 GB |
| Gradient checkpointing | bật | không lưu activation giữa các lớp, tính lại khi lan truyền ngược → đổi thời gian lấy VRAM |
| Độ chính xác số | bf16 khi tính, LoRA ở fp32 | nhanh + ổn định |
| t, b của loss | giữ nguyên giá trị pre-train | không làm đổi thứ hạng tìm kiếm (bài 7), bớt một nguồn bất ổn |
| Số epoch | tối đa 5–10, chọn epoch tốt nhất theo bộ val | val đạt đỉnh ở epoch 2, sau đó giảm = bắt đầu học thuộc |

### Câu hỏi tự kiểm tra
1. Bước 0 cho kết quả gì, và nó làm thay đổi quyết định nào?
2. Nêu ba lý do khoá tháp ảnh. Nếu catalog chủ yếu là ảnh rất khác ảnh pre-train (ví dụ ảnh X-quang), lý do nào không còn đúng?
3. Vì sao B trong LoRA khởi tạo bằng 0 mà không phải A?
4. Sau khi merge LoRA, model chạy nhanh hơn, chậm hơn hay bằng model gốc? Vì sao?

---

## Bài 5. Dữ liệu train: lấy ở đâu, xử lý ra sao

### 5.1. Nguyên tắc số 1: không rò rỉ (no leakage)

Bộ đánh giá tiếng Việt (bài 7) có 2.476 sản phẩm từ 7 shop: nemshop, aristino, canifa, biluxury, marcfashion, torano, dottie.
**Mọi** dữ liệu train phải không chạm vào bộ này, kể cả gián tiếp:

- **Không lấy sản phẩm cùng shop** với bộ đánh giá. Lý do: cùng shop thường có cùng mẫu khác màu, cùng kiểu đặt tên, cùng phông
  chụp → model "nhớ" được, điểm cao giả.
- **Không lấy cùng hãng ở tên miền khác** (bỏ nem.vn vì trùng hãng với nemshop.vn).
- **Bỏ sản phẩm có tên trùng hệt một truy vấn đánh giá** (11 tên, ví dụ các tên chung chung như "Áo Polo Nam").

Hệ quả hay: vì shop train **khác hẳn** shop đánh giá, con số đo được nói lên khả năng **tổng quát sang shop mới** — đúng tình huống
khi web thêm sản phẩm mới.

Bài học thực tế: phương án lấy thêm dữ liệu Canifa (`canifa-captions`) bị bỏ vì sau khi loại mẫu trùng mã (khác màu) với bộ đánh
giá, chỉ còn **23** sản phẩm. Kiểm tra rò rỉ không chỉ để "đúng quy trình" — nó thay đổi quyết định dữ liệu.

### 5.2. Nguồn 1 — Shop VN mới crawl (15.747 ảnh)

16 shop VN không có trong bộ đánh giá: ssstein, teelab, dirtycoins, degrey, hades, swe, icondenim, clownz, davies, mrsimple, kenta,
coupletx, yame, lamerfashion, chuu, cocosin. Các shop này chạy trên nền Haravan/Shopify, có đường dẫn công khai
`/collections/all/products.json` trả về tên, mô tả, ảnh → crawl đơn giản (`scripts/data/crawl_haravan.py`).

Mỗi sản phẩm: tối đa 3 ảnh; chữ = **tên đã làm sạch** (bỏ mã SKU, tên hãng, [khuyến mãi]) và **tên + mô tả**. Chỉ giữ quần áo
(tên có "áo/quần/đầm/váy…", bỏ phụ kiện, đồ lót, đồ trẻ em) — cùng bộ lọc với bộ đánh giá để hai bên cùng "loại bài toán".

Shop `degrey.vn` (150 sp) được tách riêng làm **bộ val** để chọn epoch.

### 5.3. Nguồn 2 — H&M song ngữ (16.405 ảnh)

**Ảnh:** bộ H&M gốc trên Kaggle cần tài khoản; đồ án dùng bản sao trên Hugging Face `tomytjandra/h-and-m-fashion-caption`
(20.491 ảnh + mô tả tiếng Anh viết thường, bỏ dấu câu).

**Ghép lại thông tin gốc:** bản sao này mất mã sản phẩm. Đồ án ghép ngược với `articles.csv` của H&M qua đoạn mô tả
(`detail_desc`) → khớp ~87%. Nhờ vậy có: **mã sản phẩm** (để biết ảnh nào cùng sản phẩm), **loại đồ, giới tính, màu, hoạ tiết**.
Chỉ giữ quần áo người lớn; 5% sản phẩm tách làm bộ val tiếng Anh (860 ảnh).

**Câu tiếng Việt — bài học về dịch máy:** thử dịch máy câu ngắn của bản sao thì kết quả rất tệ:
"solid black jersey top" → "áo đen **rắn hàng đầu**" (solid = trơn bị dịch thành "rắn", top = áo bị dịch thành "hàng đầu").
Lý do: câu viết thường, không dấu câu, thuật ngữ ngành may — máy dịch không có ngữ cảnh.

Cách sửa:
- **Câu NGẮN tiếng Việt sinh theo mẫu** từ thuộc tính có cấu trúc: loại đồ + giới tính + hoạ tiết + màu →
  "áo hai dây nữ màu đen", "quần dài nam kẻ sọc màu be nhạt". Giống cách shop VN đặt tên, và **đúng 100%** vì lấy từ dữ liệu
  có cấu trúc chứ không đoán.
- **Câu DÀI tiếng Việt** = câu ngắn + bản dịch máy của `detail_desc` **gốc** (viết hoa, có dấu câu → máy dịch tốt hơn nhiều).

Mỗi ảnh H&M có 4 câu: Anh dài, Anh ngắn, Việt ngắn, Việt dài. Mỗi lần ảnh xuất hiện trong batch, chọn ngẫu nhiên 1 câu.

### 5.4. "Group": khi nhiều ảnh cùng là một đáp án

Một sản phẩm có nhiều ảnh (nhiều góc, nhiều màu cùng mẫu). Nếu hai ảnh của cùng sản phẩm rơi vào cùng batch mà ta coi chúng là
"cặp sai" của nhau → model bị phạt vì làm đúng (**false negative**). Đồ án gán mỗi dòng một `group` (mã sản phẩm) và đặt nhãn
`+1` cho mọi ô cùng group (bài 3.4).

Giới hạn cần biết: với H&M, group = mã mẫu, gồm cả các **màu khác nhau**. Câu "áo thun màu đen" sẽ được coi là đúng cả với ảnh
màu trắng cùng mẫu nếu chúng cùng batch. Trường hợp này hiếm (32k dòng, batch 128) nên ảnh hưởng nhỏ, nhưng nên nêu nếu bị hỏi.

### Câu hỏi tự kiểm tra
1. Vì sao không được train trên các sản phẩm khác màu của cùng mẫu có trong bộ đánh giá, dù ảnh khác nhau?
2. Vì sao câu ngắn tiếng Việt cho H&M sinh theo mẫu thay vì dịch máy? Nêu ví dụ lỗi dịch.
3. False negative trong contrastive learning là gì? Đồ án xử lý nó thế nào?
4. Vì sao bộ val là một shop riêng (degrey) mà không lấy luôn từ bộ đánh giá?

---

## Bài 6. Toàn bộ quy trình train (nhìn một lượt)

```
[Dữ liệu]  H&M song ngữ (16,4k ảnh)  +  16 shop VN (15,7k ảnh)        bộ val: degrey (150) + H&M val (860)
                    │
[Cache ảnh]  tháp ảnh so400m (KHOÁ) mã hoá mọi ảnh một lần → lưu file .pt
                    │
[Mỗi bước]   lấy 128 dòng → mỗi dòng chọn ngẫu nhiên 1 câu → tháp chữ (+LoRA) → 128 vector chữ
             128 vector ảnh lấy từ cache
             ma trận 128 × 128 → nhãn +1 nếu cùng group, −1 nếu khác → sigmoid loss → cập nhật LoRA
                    │
[Mỗi epoch]  đo R@1/5/10 trên degrey + H&M val → giữ LoRA tốt nhất (theo R@10 tên ngắn của degrey)
                    │
[Cuối]       gộp LoRA vào trọng số → runs/siglip/so400m_all/merged
                    │
[Đánh giá]   CHẠY MỘT LẦN trên bộ tiếng Việt 2.476 sp (chưa từng dùng ở các bước trên)
```

Script: `scripts/data/make_siglip_train.py` (dữ liệu), `scripts/data/translate_mt.py` (dịch), `scripts/train/siglip_text_lora.py`
(train), `scripts/siglip_vn_eval.py` (đánh giá).

### Câu hỏi tự kiểm tra
1. Ở bước nào thì tháp ảnh được chạy? Bao nhiêu lần cho mỗi ảnh trong cả quá trình train?
2. Bộ đánh giá 2.476 sp được dùng ở bước nào? Nếu dùng nó để chọn epoch thì sai ở đâu?

---

## Bài 7. Đánh giá: đo thế nào cho đúng

### 7.1. Bộ đánh giá tiếng Việt

`results/siglip_vn/eval_vn.jsonl`: 2.476 sản phẩm của 7 shop VN, **chốt trước** khi chọn dữ liệu train. Mỗi sản phẩm có:
- **1 ảnh**: ảnh trải phẳng nếu shop có (865 sp, "flat"), không thì ảnh đầu tiên — thường là người mẫu mặc (1.611 sp, "first");
- **2 truy vấn**: `q_short` = tên đã làm sạch (giống người dùng gõ), `q_long` = tên + mô tả (300 ký tự).

Sản phẩm trùng tên chỉ giữ 1, để mỗi truy vấn có **đúng một** đáp án.

Vì sao báo riêng **flat**: web dùng ảnh trải phẳng (cũng là ảnh đầu vào của thử đồ) → `q_short_flat` là con số gần với web nhất.

### 7.2. Recall@K

Với mỗi truy vấn, xếp hạng **toàn bộ** 2.476 ảnh theo cosine. **R@K** = tỉ lệ truy vấn có ảnh đúng nằm trong K ảnh đầu.
- R@1: đúng ngay vị trí đầu.
- R@10: đúng trong 10 kết quả đầu — gần với trải nghiệm thật (người dùng nhìn một trang kết quả).

Lưu ý khi đọc số:
- **Phụ thuộc cỡ bộ ảnh:** 2.476 ảnh khó hơn 839 ảnh (bộ H&M test). Không so trực tiếp R@10 của hai bộ khác cỡ.
- **Chấm "đúng đúng 1 sản phẩm":** "Áo Khoác Nam Regular Fit" có thể khớp với hàng chục áo khoác nam khác trong bộ, nhưng chỉ
  một được tính là đúng. Người dùng thật sẽ hài lòng với nhiều kết quả "sai" theo cách chấm này → R@K **đánh giá thấp** độ hữu ích
  thật, nhất là R@1. Điều này áp dụng như nhau cho mọi model, nên **so sánh giữa các model vẫn công bằng**.
- `t` và `b` của loss không đổi thứ hạng (chỉ co giãn và tịnh tiến điểm số như nhau cho mọi ảnh) → không ảnh hưởng R@K.

### 7.3. So sánh hai model có ý nghĩa thống kê không: McNemar

Hai model chạy trên **cùng** 2.476 truy vấn → dữ liệu **ghép cặp**. Với mỗi truy vấn, mỗi model "đúng trong top 10" hoặc không.
Chỉ những truy vấn **hai model bất đồng** mới chứa thông tin:
- b = số truy vấn model A đúng, B sai;
- c = số truy vấn B đúng, A sai.

Nếu hai model thật sự ngang nhau, mỗi lần bất đồng giống tung đồng xu: b và c phải xấp xỉ nhau. **Kiểm định McNemar chính xác**
tính xác suất (p) để thấy chênh lệch b–c lớn như vậy chỉ do may rủi (phân phối nhị thức với n = b + c, xác suất 0,5).
p < 0,05 → chênh lệch khó là ngẫu nhiên.

Đây cũng là kiểm định đồ án đã dùng cho chấm mù thử đồ — cùng phương pháp cho cả hai đóng góp.

### 7.4. Kiểm tra trên catalog thật của web

Bộ đánh giá là ảnh **shop VN**, nhưng catalog web (`pairs_final_all.jsonl`, 10.201 sp) có ~80% ảnh **shop Hàn** (29cm, musinsa).
Khác miền → phải kiểm tra riêng. Catalog không có đáp án từng sản phẩm, nên đo bằng nhãn có sẵn:
- precision@10 **đúng loại** (áo/quần/đầm) và **đúng giới tính** cho 10 truy vấn kiểu "áo nam", "đầm nữ";
- xem bằng mắt top-5 của 10 truy vấn màu/kiểu dáng ("quần ống rộng nữ màu be", "áo sơ mi nam kẻ sọc"…).

(Script `scripts/siglip_catalog_check.py`, ảnh ở `results/siglip_vn/catalog_check/`.)

### Câu hỏi tự kiểm tra
1. Vì sao R@1 trên bộ tiếng Việt thấp (~18%) không có nghĩa là model vô dụng?
2. Hai model có R@10 lần lượt 49,9% và 50,5%. Cần thêm thông tin gì để nói model nào tốt hơn?
3. Trong McNemar, vì sao các truy vấn mà cả hai model cùng đúng (hoặc cùng sai) không được dùng?
4. Vì sao phải kiểm tra thêm trên catalog thật dù đã có bộ đánh giá 2.476 sp?

---

## Bài 8. Kết quả và cách đọc đúng

### 8.1. Bảng chính (bộ tiếng Việt 2.476 sp, R@10)

| Model | Tên ngắn | Tên ngắn, ảnh trải phẳng | Tên + mô tả | H&M val tiếng Anh (tên ngắn) |
|---|---|---|---|---|
| so400m gốc | 38,0 | 22,7 | 33,5 | 86,3 |
| so400m chỉ H&M tiếng Anh (kế hoạch cũ) | 41,2 | 26,7 | 40,3 | 94,5 |
| so400m chỉ shop VN | 50,5 | 36,0 | 52,7 | 86,3 |
| **so400m song ngữ H&M + shop VN (CHỌN)** | **49,9** | **37,5** | **53,7** | **94,4** |

(Bản base cùng cách train: 45,4 / 35,5 / 36,3 — thấp hơn so400m nên không chọn.)

### 8.2. Ba kết luận, theo đúng mức chứng cứ

**(1) Fine-tune giúp rõ rệt so với model gốc — có ý nghĩa thống kê.**
McNemar song ngữ vs gốc: tên ngắn 477 vs 182 truy vấn bất đồng; ảnh trải phẳng 165 vs 37; tên + mô tả 641 vs 140 — đều
p < 0,0001.

**(2) Mức tăng tiếng Việt đến từ dữ liệu shop VN, KHÔNG phải từ câu Việt của H&M.**
Bản "chỉ shop VN" và bản song ngữ **ngang nhau** ở tiếng Việt (McNemar p = 0,16–0,41, không có ý nghĩa). Bản "chỉ H&M tiếng
Anh" chỉ tăng ít (+3,2 điểm). → Cái model cần học là **cách shop VN đặt tên và chụp ảnh** — khớp với phát hiện ở Bước 0.

**Không được viết** trong báo cáo: "câu tiếng Việt dịch cho H&M làm tăng độ chính xác tiếng Việt". Chứng cứ không ủng hộ câu đó.

**(3) Vậy phần H&M để làm gì? — Giữ và tăng tiếng Anh.**
Bản chỉ-VN giữ tiếng Anh ở mức gốc (86,3); bản song ngữ đạt 94,4. → **Một model duy nhất tốt nhất ở cả hai ngôn ngữ**. Đây là
lý do chọn bản song ngữ, theo luật chọn **viết ra trước khi chạy** thí nghiệm đối chứng: chỉ đổi sang bản chỉ-VN nếu nó hơn
≥ 2 điểm ở cột ảnh trải phẳng (thực tế: 36,0 so với 37,5 → giữ bản song ngữ).

### 8.3. Trên catalog thật của web: chưa chứng minh được

| | Gốc | Song ngữ |
|---|---|---|
| precision@10 đúng loại | 96,0 | 91,0 |
| precision@10 đúng giới tính | 68,8 | 79,8 |

Xem ảnh thì phần "sai loại" chủ yếu do **nhãn** (áo Torano bị gán loại "other", nhiều sản phẩm không rõ giới tính), còn kết quả
thật đều là đúng loại đồ. Với 10 truy vấn màu/kiểu dáng, cả hai model đều trả về đồ phù hợp; model song ngữ kém hơn ở một truy
vấn ("áo blazer nữ màu xám" lẫn áo lông, áo đen).

→ **Giới hạn phải ghi trong báo cáo:** mức tăng đo được trên ảnh shop VN; trên catalog chủ yếu ảnh shop Hàn, chưa có bằng chứng
model train tốt hơn model gốc. Muốn có số thật cần một bộ truy vấn trên catalog được gắn đáp án bằng tay.

### 8.4. Những điểm chọn lựa cần khai báo trung thực

- Chọn so400m thay vì base, và đọc kết quả thí nghiệm đối chứng, đều **nhìn vào bộ đánh giá**. Báo cáo đủ cả các cấu hình (không
  giấu cấu hình thua). Riêng epoch thì chọn bằng bộ val riêng.
- Bộ val degrey đã **bão hoà** (R@10 ~96–97% trên 150 sp) → việc chọn epoch chỉ dựa vào chênh lệch 1–2 sản phẩm.
- Chạy lại cùng model có thể lệch ±0,2 điểm (tính toán fp16 trên GPU không tất định tuyệt đối).

### Câu hỏi tự kiểm tra
1. Dựa vào bảng 8.1, chứng minh rằng dữ liệu shop VN là nguồn chính của mức tăng tiếng Việt.
2. Nếu hội đồng hỏi "vậy bỏ H&M đi có được không?", trả lời thế nào?
3. Vì sao viết luật chọn model TRƯỚC khi chạy thí nghiệm đối chứng lại quan trọng?
4. Nêu giới hạn lớn nhất của kết quả, và cách sẽ khắc phục nếu có thêm thời gian.

---

## Bài 9. Triển khai trên web

### 9.1. Kiến trúc chạy

1. **Offline (một lần, hoặc khi thêm sản phẩm):** tháp ảnh so400m (model gốc của Google — giống hệt bản đã train vì tháp ảnh bị
   khoá) mã hoá ảnh trải phẳng của mọi sản phẩm → lưu ma trận vector. Catalog hiện tại đã có sẵn:
   `train_data/siglip/catalog_siglip2-so400m-patch14-384.pt` (thứ tự = thứ tự dòng của `pairs_final_all.jsonl`).
2. **Online:** chỉ nạp **tháp chữ** của `runs/siglip/so400m_all/merged` → mã hoá truy vấn → nhân ma trận → top-K.

### 9.2. Tài nguyên (đã đo trên RTX 4060 Laptop)

| | VRAM | Thời gian mỗi truy vấn |
|---|---|---|
| Chỉ tháp chữ, GPU, fp16 | 1,34 GB | 13,6 ms |
| Chỉ tháp chữ, CPU, fp32 (8 luồng) | 0 | 116 ms |
| Thử đồ (để so) | 4,3 GB | ~2,1 s |

Thử đồ + tìm kiếm cùng chạy trên GPU ≈ 5,6 GB < 8 GB. Nếu muốn để trống VRAM cho thử đồ, chạy tìm kiếm bằng CPU vẫn nhanh
(116 ms, người dùng không cảm thấy).

### 9.3. Quy tắc bắt buộc khi mã hoá truy vấn

Sai một trong các điểm sau → kết quả tệ đi **mà không báo lỗi**:
- Viết **thường** truy vấn (model được train/đánh giá với chữ thường).
- Đệm cố định: `padding="max_length", max_length=64, truncation=True`. SigLIP2 được train với độ dài cố định 64 token; đệm theo độ
  dài thật của câu sẽ cho vector khác.
- Vector ảnh catalog phải do tháp ảnh so400m ở 384 px tạo ra (không trộn với vector của model base).
- Chuẩn hoá vector trước khi nhân (bài 2.2).

### Câu hỏi tự kiểm tra
1. Khi web thêm 500 sản phẩm mới, cần chạy lại những gì? Khi đổi sang một bản model chữ mới, cần chạy lại những gì?
2. Vì sao có thể dùng tháp ảnh của model GỐC cho catalog dù đang dùng tháp chữ của model đã train?
3. Điều gì xảy ra nếu backend quên viết thường truy vấn? Làm sao phát hiện?

---

## Bài 10. Bảo vệ trước hội đồng: những câu sẽ bị hỏi

**"Đóng góp của em ở phần này là gì, khi SigLIP2 là của Google?"**
Không phải kiến trúc model. Đóng góp là: (1) xây bộ đánh giá tìm kiếm tiếng Việt từ shop VN thật, chống rò rỉ; (2) chẩn đoán đúng
nguyên nhân (Bước 0: không phải do ngôn ngữ mà do cách đặt tên của shop VN); (3) cách thích nghi rẻ, chạy được trên laptop 8 GB
(khoá ảnh + LoRA chữ + sigmoid loss có group); (4) thí nghiệm đối chứng tách bạch đóng góp của từng nguồn dữ liệu, kiểm định
thống kê; (5) model một-cho-hai-ngôn-ngữ tích hợp được vào web cùng thử đồ.

**"Sao không dùng Google Translate rồi tìm bằng tiếng Anh?"**
Đã thử (Bước 0): truy vấn ngắn tệ đi 37,9 → 27,1 vì mất tên riêng/thuật ngữ, thêm độ trễ và phụ thuộc dịch vụ ngoài.

**"Sao không train cả tháp ảnh?"**
Vấn đề đo được nằm ở phía chữ; dữ liệu fine-tune (32k ảnh) quá nhỏ so với pre-train (hàng tỉ ảnh) — train ảnh dễ làm hỏng; khoá
ảnh cho phép cache, train trên laptop, và không phải mã hoá lại catalog. Đây là phương pháp LiT đã được công bố.

**"R@1 chỉ 18% thì có dùng được không?"**
Cách chấm chỉ công nhận đúng 1 sản phẩm trong khi nhiều sản phẩm tên gần trùng; R@10 ~50% và ảnh trên catalog cho thấy kết quả
thực tế phù hợp. Chênh lệch so với model gốc có ý nghĩa thống kê.

**"Có overfit không?"**
Theo dõi bộ val riêng mỗi epoch: đạt đỉnh ở epoch 2 rồi giảm → chọn epoch 2. Bộ đánh giá gồm shop hoàn toàn khác shop train,
nên số đo là khả năng tổng quát sang shop mới.

**"Tại sao lại có H&M nếu nó không giúp tiếng Việt?"**
Nó giúp tiếng Anh (86 → 94) mà không làm giảm tiếng Việt → một model phục vụ cả hai ngôn ngữ. Ghi rõ kết quả đối chứng, không
nói quá.

**"Giới hạn?"**
(1) Chưa chứng minh được cải thiện trên catalog chủ yếu ảnh shop Hàn; (2) bộ đánh giá chấm một-đáp-án, đánh giá thấp R@1;
(3) bộ val nhỏ, đã bão hoà; (4) một số lựa chọn (so400m vs base) nhìn vào bộ đánh giá — đã báo cáo đủ mọi cấu hình.

### Câu hỏi tự kiểm tra cuối
1. Trình bày trong 60 giây toàn bộ phần tìm kiếm: bài toán → phương pháp → kết quả → giới hạn.
2. Vẽ lại sơ đồ bài 6 không nhìn tài liệu.
3. Nếu chỉ còn 1 tuần, việc nào nên làm để có số đo trên catalog thật? Mô tả thí nghiệm nhỏ nhất.

---

## Tài liệu tham khảo

- Radford và cộng sự (2021). *Learning Transferable Visual Models From Natural Language Supervision* (CLIP).
- Zhai và cộng sự (2022). *LiT: Zero-Shot Transfer with Locked-image text Tuning*. CVPR.
- Zhai và cộng sự (2023). *Sigmoid Loss for Language Image Pre-Training* (SigLIP). ICCV.
- Tschannen và cộng sự (2025). *SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding,
  Localization, and Dense Features*.
- Hu và cộng sự (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
- McNemar (1947). *Note on the sampling error of the difference between correlated proportions or percentages*.
