# Lời thoại bảo vệ 5 phút: phần AI (Hải, trang 13–19)

> RIÊNG TƯ, không commit. Chữ trong [ngoặc vuông] là động tác, không đọc. **Chữ đậm** là chữ hoặc khối có sẵn trên slide: quên thì nhìn vào đó.
> Mỗi đoạn là một khối trên slide, đi từ trái sang phải, từ trên xuống dưới. Hỏi xong thì dừng 1 giây rồi mới trả lời.
> Ước tính 4 phút 45 giây ở tốc độ 200 tiếng/phút, khoảng 5 phút 10 giây nếu nói chậm (180 tiếng/phút), đã tính lúc dừng, chỉ slide và bấm trang. Chưa bấm giờ thật. Bấm giờ mà quá 5 phút thì bỏ câu livestream ở trang 14, rồi đến "đo bằng bộ đánh giá em tự xây" ở trang 18.
> Trang 17, khung đỏ (9/9 chức năng): không nói, để hội đồng tự đọc; còn dư giờ thì thêm "Trên website, 9/9 chức năng đều đạt."

## Trang 13: Thử đồ ảo

Em cảm ơn bạn Vinh. Kính thưa các thầy, em là Nguyễn Xuân Hải, phụ trách phần AI.

Từ những khó khăn của khách mà bạn Vinh vừa nêu, nhóm em đề xuất bốn tính năng AI.

Em xin bắt đầu từ câu hỏi bạn Vinh vừa đặt ra: làm sao để khách thấy chiếc áo trên chính người mình? [dừng 1 giây] Câu trả lời là **thử đồ ảo**. [chỉ dải 5 bước] Khách chỉ cần gửi một tấm ảnh. Hệ thống **chuẩn hóa**, **kiểm tra**, tạo **mặt nạ**, **sinh ảnh**, rồi **dán lại** để giữ nguyên gương mặt.

[chỉ biểu đồ trái] Vậy tại sao em không chọn mô hình nổi tiếng là **IDM-VTON**, mà lại chọn **DeCo-VTON**? [dừng 1 giây] Vì IDM-VTON cần hơn **16 GB** bộ nhớ GPU, trong khi laptop của em chỉ có 8 GB. Nói vui thì hai cái máy như của em cộng lại vẫn không đủ bộ nhớ, mà dạo này RAM lại đang đắt. [dừng 1 giây] Nên em chấm mù các mô hình chạy vừa máy, và DeCo-VTON dẫn đầu với **72%** ảnh dùng được.

[chỉ biểu đồ giữa] Đã dẫn đầu rồi, sao còn phải tinh chỉnh? [dừng 1 giây] Vì hơn một phần tư số ảnh vẫn hỏng, mà dữ liệu có sẵn chủ yếu là người mẫu phương Tây, nên em **tự thu thập** gần 6.000 cặp ảnh từ các cửa hàng **châu Á**.

[chỉ khung đỏ] Có dữ liệu rồi, nhưng tác giả mô hình không công bố code huấn luyện, như quán ngon giấu công thức, nên em đọc bài báo rồi tự nấu lại. [dừng 1 giây] Mà mô hình cũng như sinh viên, học bài mới là bài cũ trả hết cho thầy. Để **bớt quên**, em **trộn thêm 2.000 cặp DressCode**, rồi **trộn trọng số với mô hình gốc**. Kết quả là **DeCo-FT**, chạy gọn trong **8 GB**.

## Trang 14: Tìm kiếm, gợi ý, chatbot

[chỉ dải xanh] Nhưng muốn thử thì trước hết khách phải tìm ra món đồ. Ví dụ khách gõ "áo khoác mặc đi Đà Lạt", chẳng sản phẩm nào có tên như vậy, làm sao để máy hiểu? [dừng 1 giây] Nhóm em làm **tìm kiếm** bằng **SigLIP2**: đổi cả ảnh sản phẩm lẫn câu của khách thành **vector**, rồi chọn món gần nghĩa nhất. Em **tinh chỉnh** thêm phần hiểu chữ cho tiếng Việt.

[chỉ dòng chữ dưới dải xanh] Tìm được rồi, khách còn muốn xem thêm món phù hợp, nên em **dùng lại vector ảnh** để **gợi ý**.

[chỉ dải tím] Còn khi phân vân, khách có thể hỏi **chatbot**. Nhưng làm sao để nó không bịa ra sản phẩm? [dừng 1 giây] Chatbot phải **gọi công cụ** để tra sản phẩm thật, rồi máy chủ **kiểm tra** lại từng **mã**. Nó được phép nói hay như livestream chốt đơn, nhưng không được bán món cửa hàng không có.

## Trang 15: Số liệu

Vậy kết quả có tốt thật không? [dừng 1 giây]

[biểu đồ trái] Với **thử đồ**, trên **142 mẫu** mới, khác bộ ảnh lúc nãy, tỉ lệ ảnh dùng được tăng từ **63** lên **68%**.

[biểu đồ giữa] Với **tìm kiếm** bằng **câu ngắn**, khả năng có đúng sản phẩm trong mười kết quả đầu tăng từ **38** lên gần 50%.

[biểu đồ phải] Còn **chatbot** đạt **68 trên 70** kịch bản.

## Trang 16: Ví dụ

[chỉ hàng trên] Hàng trên là ca **cải thiện**: mô hình gốc được một trên ba người chấm, DeCo-FT được cả ba.

[chỉ hàng dưới] Hàng dưới là ca **cả hai hỏng**, vì tay giơ cao và áo khoác mở. Đây là hạn chế em cần khắc phục: trước mắt website hướng dẫn khách đứng thẳng, sau này em sẽ bổ sung ảnh tư thế khó.

[chỉ bên phải] Với tìm kiếm, đây là câu **"ao so mi trang"**, gõ không dấu. Mô hình gốc chỉ đúng một trên năm, bản tinh chỉnh đúng cả năm.

## Trang 17: Đánh giá

[chỉ biểu đồ trái] Nhưng ba người chấm thì có ít quá không? [dừng 1 giây] Em hỏi thêm **109 người** trên **15 cặp ảnh**: DeCo-FT **thắng 10, thua 5**.

[chỉ khung cam] Kết quả cùng chiều với chấm mù, nhưng **số mẫu còn ít** nên em chưa dám khẳng định.

## Trang 18: Đóng góp, hạn chế, hướng phát triển

[chỉ cột đỏ] **Đóng góp** của nhóm em là một cửa hàng **đủ quy trình mua bán**, có thử đồ ảo chạy được ngay trên laptop **8 GB**, và tìm kiếm hiểu tiếng Việt, đo bằng **bộ đánh giá** em **tự xây**.

[chỉ cột cam] **Hạn chế** là **chưa** thử được **đầm, áo dài**, và **mới chạy local** nên chưa có khách thật.

[chỉ cột xanh] Vì vậy em sẽ thêm dữ liệu **đầm**, đưa hệ thống lên **máy chủ**, rồi cho AI học từ **lượt bấm** và **lịch sử mua hàng**, để càng dùng càng hiểu khách.

## Trang 19: Cảm ơn

Em xin cảm ơn thầy Nguyễn Quang Huy, và cảm ơn hội đồng đã lắng nghe. Em **kính mong nhận được câu hỏi và góp ý** của các thầy.

---

## Phao nhớ nhanh (không đọc)

| Trang | Nhìn vào | Ý chính |
|---|---|---|
| 13 | 5 bước → biểu đồ trái → giữa → khung đỏ | Bốn tính năng → câu hỏi của Vinh → thử đồ ảo, quy trình → sao không chọn IDM mà chọn DeCo (16 GB, RAM đắt, 72%) → sao tinh chỉnh (6.000 cặp) → giấu công thức, tự nấu lại → trả thầy, bớt quên (DressCode, trộn trọng số) → DeCo-FT 8 GB |
| 14 | dải xanh → dòng chữ dưới → dải tím | muốn thử phải tìm ra đã ("Đà Lạt") → vector → tiếng Việt; tìm được rồi, muốn xem thêm → gợi ý; phân vân → chatbot → không bịa → công cụ, kiểm tra mã |
| 15 | trái → giữa → phải | 63→68, 38→50, 68/70 |
| 16 | hàng trên → hàng dưới → bên phải | tốt → hỏng (hướng dẫn đứng thẳng, thêm ảnh tư thế khó) → "ao so mi trang" 1/5→5/5 |
| 17 | trái → khung cam | 109 người, 10–5 → mẫu còn ít |
| 18 | đỏ → cam → xanh | cửa hàng đủ quy trình, thử đồ 8 GB, tìm kiếm tiếng Việt → chưa có đầm, áo dài, chưa có khách thật → thêm dữ liệu đầm, máy chủ, càng dùng càng hiểu khách |
| 19 | dòng chữ giữa | cảm ơn thầy Huy, hội đồng → xin câu hỏi, góp ý |

**Không có trên slide, phải thuộc:**
- Câu mở đầu: cảm ơn Vinh, xưng tên, bốn tính năng AI, rồi nhắc lại câu hỏi cuối của Vinh (trang 13)
- 7 câu tự hỏi: làm sao để khách thấy chiếc áo trên chính người mình? sao không chọn IDM-VTON nổi tiếng mà chọn DeCo-VTON? sao còn tinh chỉnh? làm sao để máy hiểu? làm sao chatbot không bịa? kết quả có tốt thật không? ba người chấm có ít quá không?
- Câu hài: hai cái máy, RAM đắt; quán ngon giấu công thức; bài cũ trả hết cho thầy (trang 13); livestream chốt đơn (trang 14)
- "Dữ liệu có sẵn chủ yếu là người mẫu phương Tây"; "tác giả DeCo-VTON không công bố code huấn luyện", em tự viết lại (trang 13)
- Ca hỏng (trang 16): trước mắt hướng dẫn khách đứng thẳng, sau này bổ sung ảnh tư thế khó
- Câu nối giữa các tính năng (trang 14): muốn thử thì phải tìm ra món đồ đã → tìm kiếm; tìm được rồi, muốn xem thêm → gợi ý; khi phân vân thì hỏi → chatbot
- "Áo khoác mặc đi Đà Lạt" (trang 14)
