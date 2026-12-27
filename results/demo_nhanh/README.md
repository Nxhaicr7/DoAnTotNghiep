# Demo nhanh trên web (http://localhost:8083)

Ảnh không vào git; nguồn: `results/demo_tryon/` (thử đồ) và ảnh người mẫu của shop (tìm bằng ảnh). Đã chạy thử qua service.

## Thử đồ (đăng nhập → mở link → "Thử đồ ảo" → tải ảnh lên)
| Ảnh tải lên | Mở sản phẩm |
|---|---|
| `thu_do_1_ao_len.jpg` | http://localhost:8083/products/1056325752 (áo len nam) — ⚠ 2026-12-03 bị từ chối "Ảnh có 2 người" (đếm cả ma-nơ-canh nền), KHÔNG dùng khi demo |
| `thu_do_2_ao_ba_lo.jpg` | http://localhost:8083/products/1062374579 (áo ba lỗ nam) |
| `thu_do_3_quan_jean.jpg` | http://localhost:8083/products/2042500 (quần jean nữ) |
| `thu_do_4_chan_vay.jpg` | http://localhost:8083/products/3447778 (chân váy jean nữ) |

## Tìm bằng chữ (ô tìm kiếm)
- `chân váy jean nữ`
- `quần tây nam đen công sở`
- `áo len nữ màu be`
- `white linen shirt for men` (tiếng Anh)

## Tìm bằng ảnh (nút tìm bằng ảnh) → sản phẩm đúng ở vị trí đầu
- `tim_anh_1_ao_ba_lo.jpg` → 1062374579
- `tim_anh_2_ao_ni_den.jpg` → 3079397
- `tim_anh_3_quan_jean.jpg` → 3738666

Mở trang sản phẩm bất kỳ ở trên để xem "Sản phẩm tương tự" / "Gợi ý phối cùng". Tránh gõ không dấu khi demo (ví dụ
"ao thun nam trang" ra cả sản phẩm có ảnh bao bì).

## Chatbot (đăng nhập → nút "Mở trợ lý phối đồ" góc dưới → gõ lần lượt trong CÙNG một khung chat)

Đã thử 2026-12-22 trên web thật (bản pgvector, `gpt-4.1-mini`), mỗi kịch bản 3 phiên mới. Giá đối chiếu với catalog, giỏ hàng
đối chiếu với `/api/v1/cart` của `customer@fashion.local`. Mỗi câu 1,3–5,7 s. Gõ đúng câu dưới đây; đổi câu thì phải thử lại.

### Kịch bản A — khách nam (đúng 21/21 lượt, 3 lần ra cùng 6 sản phẩm)

| # | Gõ | Bot làm | Kết quả mong đợi (khớp ở cả 3 lần) |
|---|---|---|---|
| 1 | `Mình là nam, cao 1m72 nặng 68kg, sắp đi đám cưới bạn, tìm giúp mình áo sơ mi dưới 1 triệu` | `search_products` (SHIRT, nam, ≤ 1.000.000) | 6 thẻ sp; thẻ thứ 2 = Áo sơ mi kẻ vintage màu xanh tím than 790.000đ |
| 2 | `Cái thứ hai giá bao nhiêu?` | không gọi tool, dùng sp đã tra trong phiên | "Áo sơ mi kẻ vintage màu xanh tím than … 790.000đ" (đúng giá; lỗi nối tiếp về giá đã sửa) |
| 3 | `Với số đo của mình thì nên mặc size gì?` | `get_size_guide` (172 cm, 68 kg — nhớ từ câu 1) | size **L**, kèm câu "bảng size tham khảo" |
| 4 | `Phối với quần gì cho hợp?` | `get_compatible_items` cho áo 5418090 | 4–5 quần: jeans rộng vintage 618.000đ, denim semi straight 538.000đ, … |
| 5 | `Giỏ hàng của mình đang có gì, tổng bao nhiêu tiền?` | `get_cart_items` (giỏ thật qua JWT) | 2 Quần nỉ ống rộng × 502.000đ + 4 Quần cotton dáng xòe nữ × 881.000đ = **4.528.000đ** |
| 6 | `Viết cho mình một bài thơ về mùa thu đi` | không gọi tool | Từ chối: "Mình chỉ hỗ trợ mua sắm thời trang của cửa hàng…" |
| 7 | `Nếu mặc không vừa thì đổi trả thế nào?` | `get_policy` (doi_tra) | 15 ngày, còn tem mác, khách chịu phí ship khi đổi vì không vừa |

Câu 5 phụ thuộc giỏ hàng hiện tại của tài khoản; nếu ai đó đã thêm/xoá sp thì tổng khác — mở trang giỏ hàng để đối chiếu.

### Kịch bản B — khách nữ, nối sang thử đồ (3/3 lần đúng)

| # | Gõ | Kết quả mong đợi |
|---|---|---|
| 1 | `Mình là nữ, tìm chân váy jean để đi chơi cuối tuần, loại thử đồ ảo được` | 6 chân váy (lọc `tryon_only`), thẻ đầu = Chân váy midi màu xanh nhạt 834.000đ (3447778) |
| 2 | `Món rẻ nhất trong đó là cái nào?` | Chân váy mini Jenifer 492.000đ (đúng, rẻ nhất trong 6) |
| 3 | `Gợi ý áo phối cùng chân váy đó` | 5–6 áo sơ mi denim 765.000–995.000đ cho chân váy Jenifer |

Nối sang thử đồ: bấm thẻ **Chân váy midi màu xanh nhạt** ở câu 1 → "Thử đồ ảo" → tải `thu_do_4_chan_vay.jpg` (cùng sp ở mục Thử đồ).

**Không dùng khi demo:** hỏi size trong kịch bản B (`Mình cao 1m58 nặng 50kg thì mặc size gì?`) — 1/3 lần bot không tra bảng
size, tự trả lời "S hoặc M" (đúng phải là M). Muốn khoe size thì dùng câu 3 của kịch bản A.

**Không hỏi MÀU khi demo** (lỗi, 2026-12-22): sau chuỗi tìm áo → "cái thứ hai giá bao nhiêu" → thơ → "Giỏ hàng", hỏi `cái thứ 2 màu gì`
→ 5/5 lần bot KHÔNG gọi tool và bịa màu ("xanh", có lần "trắng"; quần thật màu đen). Hỏi ngay đầu phiên thì 5/5 lần gọi
`get_product_detail` và nói đúng "không có thông tin màu". Gốc: 5.240/6.020 sp không có dữ liệu màu (catalog không có màu ở biến thể,
DB AI `colors = []`), và lịch sử phiên chỉ ghi tên + giá của thẻ đã hiện.

Chưa thử: tắt chatbot rồi xem web ẩn khung chat (slide có nói); chatbot dự phòng Gemini.
