# Lời thoại bảo vệ — phần AI (Nguyễn Xuân Hải, trang 13–19)

> RIÊNG TƯ, không commit (cùng loại với PROJECT_STATUS.md). Khớp với `HT_TMĐT_thời_trang_tích_hợp_AI_thử_đồ.pdf` (19 trang, 18/12).
> Số trang ghi ở đây là số trang trong PDF 19 trang, KHÔNG phải số 9–15 trong `HOC_BAO_VE_TONG_HOP.md` (bản 15 trang cũ).
> Giả định thời gian: khoảng 1–1,5 phút mỗi trang → phần của Hải khoảng 8–9 phút. Kiểm lại quy định thời gian của hội đồng.
> Chữ trong [ngoặc vuông] là chỉ dẫn động tác, không đọc. `(cười nhẹ)` = chỗ để hội đồng cười, nói chậm lại, không tự cười trước.

---

## A. Rà slide trước khi bảo vệ (27/12)

**Phải sửa / phải chuẩn bị câu trả lời**

1. **Trang 6, Uniqlo, cột "Tìm bằng câu, ảnh" đang là ✗, nhận xét ghi "chưa trang nào có… tìm bằng hình ảnh".** Sai: app StyleHint
   của Uniqlo (chính slide đang nhắc tên) cho chụp ảnh để tìm món tương tự của Uniqlo/GU. Hội đồng ai biết Uniqlo là bắt được.
   Sửa một trong hai: (a) đổi ô đó thành "một phần"; hoặc (b) thu hẹp câu nhận xét: "trên website bán hàng tại Việt Nam của 5 trang
   khảo sát, chưa trang nào có…". Câu trả lời nếu bị hỏi: "StyleHint là app riêng, tìm theo ảnh trong kho Uniqlo/GU; trên website
   Uniqlo Việt Nam em khảo sát thì chưa có tìm bằng câu mô tả hay thử đồ ảo." (Phần này của Vinh — báo Vinh.)
2. **Trang 4: lý do trả hàng số 1 là kích cỡ, dáng (53%), nhưng thử đồ ảo 2D KHÔNG đo kích cỡ.** Đây là câu hỏi dễ bị hỏi nhất về logic
   đề tài. Trả lời: "Thử đồ giúp phần 'kiểu, dáng, màu có hợp với mình không'; kích cỡ thì website có bảng size cho từng sản phẩm và
   chatbot có công cụ tra bảng size. Đồ án không khẳng định đã giảm tỷ lệ trả hàng — chưa có khách thật nên chưa đo (đã ghi ở hạn chế)."
   Không nói "thử đồ giúp chọn đúng size".
3. **Trang bìa vẫn "Hà Nội, 2026"** — `slide/main.tex` dòng 75 và 311 còn TODO; nên ghi "Hà Nội, 27/12/2026".
4. **Chatbot chậm hơn B1 khoảng 1,2 s** (2,91 − 1,71, Bảng 3.12). Slide trang 17 đã sửa trong `slide/main.tex` (22/12). Quyển mục 3.5.4 còn ghi
   1,1 s — đó là chênh lệch với B2 (2,91 − 1,83).

**Cặp số dễ bị hỏi vặn (đã khớp slide, chỉ cần thuộc)**

| Hỏi | Trả lời |
|---|---|
| Trang 13 ghi 72%, trang 15 ghi 68%? | Hai bộ khác nhau. 72% = 150 ảnh dùng để CHỌN mô hình, so 4 mô hình. 63% → 68% = 142 mẫu MỚI giữ riêng, so gốc với DeCo-FT. |
| 142 mẫu hay 137 sản phẩm? | 142 mẫu chấm, lấy từ 137 sản phẩm giữ riêng + ảnh người ngoài. |
| Thử đồ 2,4 s hay 3,2–3,3 s? | 2,4 s đo trong script (mô hình nạp sẵn). 3,2–3,3 s đo từ lúc bấm nút trên web (tải ảnh, gateway, kiểm tra người, dán lại). |
| Chatbot 68/70 có chạy lại trên bản mới chưa? | Chưa. Đo 10/11 trên bản cũ; slide đã ghi rõ. Bản mới đã kiểm câu hỏi nối tiếp về giá (51/51) và kiểm thử web 9/9. |
| Train cả đầm (662 cặp) sao không cho thử đầm? | Có train và có đánh giá: đầm chỉ 52%, tinh chỉnh không cải thiện → chủ động không mở cho khách. |
| 3 người chấm là ai? | 2 thành viên nhóm + 1 người ngoài, chấm mù (ẩn tên, xáo A/B). Không gọi là "chuyên gia". Vì vậy có thêm khảo sát 109 người ngoài. |
| Tìm bằng ảnh có tinh chỉnh không? | Không. Phần ảnh khoá → tìm bằng ảnh là zero-shot (R@10 69,7%). |
| Thử đồ / tìm kiếm có tự kiểm JWT không? | Không. Đi qua cổng API đã kiểm token + firewall. Chatbot tự kiểm JWT. Đây là hạn chế. |

**Câu tuyệt đối không nói:** "có ý nghĩa thống kê", "tốt bằng IDM-VTON", "gợi ý phối đồ thông minh" (chỉ là phương pháp cơ sở),
"giảm tỷ lệ trả hàng", "chuyên gia chấm", "ảnh demo là chất lượng chung".

---

## B. Lời thoại

### Cuối trang 12 — câu chuyển của Vinh (Vinh nói)

> "…Bên trong khối AI trên sơ đồ kiến trúc là bốn tính năng. Em xin mời bạn Hải trình bày phần AI."

### Trang 13 — Phương pháp (1/2): thử đồ ảo  (~1,5 phút)

> Em cảm ơn Vinh. Kính thưa hội đồng, em là Hải, em xin trình bày phần AI.
>
> [CHỖ ĐỂ ĐIỀN — chỉ nói nếu là chuyện THẬT của bạn, không có thì xoá: "Thú thật, em là người rất ngại vào phòng thử đồ / từng đặt
> một chiếc áo online, về mặc lên thì… khác hẳn ảnh người mẫu." Một câu thôi.]
>
> Thử đồ ảo nghe thì đơn giản: khách đưa ảnh của mình, chọn một món, hệ thống trả lại ảnh khách đang mặc món đó. [chỉ dải 5 bước]
> Bên trong có năm bước: chuẩn hóa ảnh về tỉ lệ 3:4, kiểm tra ảnh có đúng một người, tạo mặt nạ cho vùng cần thay đồ, sinh ảnh bằng mô
> hình khuếch tán trong 10 bước, rồi dán kết quả lại lên ảnh gốc để giữ nguyên mặt, tay và nền.
>
> Khó nhất là chọn mô hình. Mô hình nổi tiếng IDM-VTON cần khoảng 16,4 GB bộ nhớ GPU, trong khi máy chạy thật của nhóm là laptop 8 GB.
> Nói theo ngôn ngữ thời trang thì mô hình mặc size 16, còn máy em chỉ có size 8 — nên phải loại. `(cười nhẹ)`
> [chỉ biểu đồ trái] Trong các mô hình vừa 8 GB, em cho chấm mù trên 150 ảnh đời thường: DeCo-VTON đạt 72% ảnh dùng được, hơn hẳn
> mô hình đứng thứ hai là 43%. Con số 72% này là trên bộ dùng để chọn mô hình — kết quả cuối em đo trên bộ ảnh khác, ở trang 15.
>
> [chỉ biểu đồ giữa] Mô hình gốc học chủ yếu trên ảnh người mẫu phương Tây, chụp studio. Nên em tự thu thập 5.919 cặp ảnh từ các cửa
> hàng thời trang châu Á, và giữ riêng 137 sản phẩm không cho mô hình nhìn thấy khi huấn luyện.
>
> [chỉ khung phải] Em tinh chỉnh toàn bộ UNet 2.000 bước. Có một vấn đề: học cái mới thì mô hình dễ quên cái cũ — giống học dồn trước
> thi. Em xử lý bằng hai cách: trộn thêm 2.000 cặp DressCode vào dữ liệu, và lấy mô hình gốc cộng 70% phần thay đổi học được. Mô hình cuối
> em gọi là DeCo-FT, chạy khoảng 4,2 GB, vừa laptop.

### Trang 14 — Phương pháp (2/2): tìm kiếm, gợi ý, chatbot  (~1,5 phút)

> Ba tính năng còn lại đi theo một nguyên tắc: AI chỉ làm phần AI làm tốt, còn dữ liệu thật thì lấy từ hệ thống.
>
> [dải xanh] Với tìm kiếm, khách người Việt hay gõ kiểu "áo khoác mặc đi Đà Lạt", hoặc gõ không dấu, chứ không gõ đúng tên sản phẩm.
> Em dùng SigLIP2, mô hình biến cả chữ và ảnh thành vector để so nghĩa. 6.437 ảnh của 6.020 sản phẩm được chuyển thành vector từ trước,
> lưu trong pgvector. Khi khách gõ câu hoặc tải ảnh lên, hệ thống so độ giống và lọc ngay trong cơ sở dữ liệu. Sản phẩm khớp đúng tên vẫn
> được xếp lên trước, rồi mới đến điểm AI — để AI không "sáng tạo" quá khi khách đã gõ đúng tên.
> Em chỉ tinh chỉnh phần hiểu chữ bằng LoRA, phần ảnh giữ nguyên, nên vector ảnh tính một lần là dùng được. Gợi ý sản phẩm dùng lại
> chính các vector ảnh này — đây là phương pháp cơ sở, không phải đóng góp chính.
>
> [dải tím] Với chatbot, rủi ro lớn nhất của mô hình ngôn ngữ là nó trả lời rất tự tin, kể cả khi sai. Nên em không cho nó tự do: mô hình
> chỉ được gọi 6 công cụ chỉ đọc, tối đa 3 vòng, rồi trả về JSON gồm câu trả lời và mã sản phẩm. Máy chủ kiểm tra từng mã: mã nào không do
> công cụ trả về thì bỏ. Nói vui là chatbot được phép nói hay, nhưng không được phép bán hàng không có trong kho. `(cười nhẹ)`
> Lịch sử hội thoại lưu ở Redis, tự xóa sau 2 giờ; nếu cả mô hình chính lẫn dự phòng đều lỗi thì website ẩn chatbot, khách vẫn mua bình thường.

### Trang 15 — Kết quả (1/2): số liệu  (~1,5 phút, nói nghiêm túc)

> Kết quả đo được của ba tính năng.
>
> [biểu đồ trái] Thử đồ: chấm mù trên 142 mẫu mới, giữ riêng. Tỉ lệ dùng được tăng từ 63% lên 68%, tăng rõ nhất ở áo, từ 69% lên 79%.
> Trong 14 mẫu mà hai mô hình cho kết quả khác nhau, 10 mẫu nghiêng về DeCo-FT, 4 mẫu về mô hình gốc. Đầm đứng yên ở 52% — lý do website
> chưa cho thử đầm.
>
> [biểu đồ giữa] Tìm kiếm trên bộ đánh giá tiếng Việt 2.476 sản phẩm, em tự xây và không dùng để huấn luyện. Tỉ lệ tìm thấy sản phẩm đúng
> trong 10 kết quả đầu, với câu ngắn, tăng từ 38,0% lên 49,9%; câu dài từ 33,5% lên 53,7%. Trên 121 truy vấn gán nhãn tay, kết quả đầu
> tiên đúng ý tăng từ 56,2% lên 74,4%. Tìm bằng ảnh, chưa tinh chỉnh, đạt 69,7%.
>
> [biểu đồ phải] Chatbot đạt 68 trên 70 kịch bản, so với 65 khi đưa sẵn ứng viên đúng, và 58 khi dùng RAG không có công cụ. Số này đo
> ngày 10/11 trên bản trước, chưa chạy lại trên bản hiện tại.

### Trang 16 — Kết quả (2/2): ví dụ  (~1 phút)

> [hàng trên] Đây là một ca cải thiện: thử chiếc quần jean. Mô hình gốc chỉ 1 trên 3 người chấm thấy dùng được, DeCo-FT được cả 3.
>
> [hàng dưới] Và đây là một ca cả hai cùng hỏng: người mẫu giơ tay cao, áo khoác mở. Hiện tại mô hình làm tốt nhất khi khách đứng
> tương đối thẳng — còn tạo dáng "check-in" quá đà thì mô hình cũng… bối rối như em lúc đi chụp kỷ yếu. `(cười nhẹ)` Đây là hạn chế
> em ghi ở trang 18.
>
> [bên phải] Còn đây là tìm kiếm với câu "ao so mi trang" gõ không dấu — kiểu gõ rất quen của sinh viên lúc nhắn tin vội. Mô hình gốc
> hiểu được "sơ mi" nhưng không hiểu "trắng": 5 kết quả đầu phần lớn là sơ mi xanh, tím, chỉ 1 món đúng ý. Bản tinh chỉnh song ngữ trả về 5 trên 5
> món sơ mi trắng, dù câu gõ không dấu.

### Trang 17 — Đánh giá và thảo luận  (~1,5 phút, nói nghiêm túc)

> Nhóm tách rõ phần đã có bằng chứng và phần chưa đủ khẳng định.
>
> [trái] Vì số mẫu chấm mù còn ít, em làm thêm khảo sát: 109 người xem 15 cặp ảnh lấy từ chính bộ này, không biết ảnh nào của mô hình nào. 40% lượt chọn
> DeCo-FT, 27% chọn mô hình gốc, 33% thấy ngang nhau; tính theo cặp ảnh, DeCo-FT thắng 10, thua 5. Cùng chiều với chấm mù.
>
> [khung xanh] So với phương án đối chứng: cách "dịch câu tiếng Việt sang tiếng Anh rồi tìm" còn kém hơn cả mô hình gốc, 27,1% so với
> 38,0% — tức là không thể đi đường tắt bằng dịch máy. Chatbot hơn rõ RAG, nhỉnh hơn phương án đưa sẵn ứng viên, đổi lại chậm hơn
> khoảng 1,2 giây.
> Có một lỗi em thấy rất đáng kể: khi khách hỏi nối tiếp "thế cái đó giá bao nhiêu", có lần chatbot báo 1.290.000 đồng cho món giá thật
> 881.000 đồng — rất tự tin. Em sửa bằng cách lưu giá thật vào lịch sử hội thoại và để chương trình tự tính tổng tiền: số lần trả lời đúng tăng từ 24/51 lên 51/51.
>
> [khung cam] Những điểm chưa đủ khẳng định: thử đồ mới có 142 mẫu và 15 cặp khảo sát; đầm chỉ 52%; tìm bằng ảnh mới đo trên ảnh cửa hàng,
> gợi ý chưa có người dùng thật đánh giá.
>
> [khung đỏ] Trên website, kiểm thử tự động 9 trên 9 chức năng đạt: thử đồ 3,2 đến 3,3 giây, chatbot 7,3 giây. Và khi em cố tình tắt
> dịch vụ AI, khách vẫn tìm được sản phẩm theo tên.

### Trang 18 — Đóng góp, hạn chế, hướng phát triển  (~1,5 phút)

> [đọc theo hàng ngang: mỗi hạn chế đi với một hướng]
> Về đóng góp: một hệ thống thương mại điện tử đủ quy trình mua bán, đơn hàng – kho – tiền khớp nhau nhờ Saga và Outbox, phần này Vinh đã
> trình bày. Phần AI có ba đóng góp: bộ 5.919 cặp ảnh châu Á cùng mô hình thử đồ tinh chỉnh chạy được trên 8 GB; bộ đánh giá tìm kiếm tiếng
> Việt tự xây; và chatbot chỉ hiện sản phẩm có thật.
>
> Hạn chế em xin nói thẳng: thử đồ còn kém ở tư thế khó, chưa hỗ trợ đầm và áo dài — hướng sửa là thêm dữ liệu tư thế khó và tăng độ phân
> giải. Tìm bằng ảnh chưa tinh chỉnh, chưa có truy vấn thật — cần ghi nhận truy vấn và lượt bấm của khách. Gợi ý phối đồ hay chọn cùng tông
> màu — cần đưa lịch sử mua hàng vào. Chatbot phụ thuộc mô hình bên ngoài, mô hình dự phòng chưa được đánh giá. Hệ thống mới chạy local,
> chưa kiểm thử tải. Và quan trọng: chưa có khách thật nên chưa đo được việc giảm tỷ lệ trả hàng — đó là việc cần làm khi triển khai lên
> máy chủ có tên miền, HTTPS và GPU.

### Trang 19 — Tổng kết và cảm ơn  (~30 giây)

> Tóm lại, nhóm đã xây được một cửa hàng thời trang trực tuyến chạy đủ quy trình, trong đó AI giúp khách thấy mình mặc trông thế nào,
> tìm được món đồ bằng chính câu chữ của mình, và hỏi một người tư vấn không bịa sản phẩm.
>
> Em xin chân thành cảm ơn thầy Nguyễn Quang Huy đã hướng dẫn nhóm, và cảm ơn hội đồng đã lắng nghe. AI của nhóm thử đồ trước được,
> nhưng câu hỏi của hội đồng thì chúng em không thử trước được — `(cười nhẹ)` kính mong nhận được câu hỏi và góp ý của quý thầy cô.
> [chuyển sang video demo nếu hội đồng cho phép]

---

## C. Cách nói

- Câu đùa: chỉ 3–4 chỗ có `(cười nhẹ)`, nói xong dừng 1 giây rồi đi tiếp. Hội đồng không cười thì cứ đi tiếp, đừng giải thích câu đùa.
- Trang 15, 17, 18 nói nghiêm túc; đây là nơi hội đồng nghe số, đùa ở đây dễ bị coi là xem nhẹ kết quả.
- Bấm giờ khi tập: nếu quá 9 phút, cắt trước đoạn số phụ ở trang 15 (121 truy vấn, 69,7%) và câu "học dồn trước thi" ở trang 13.
