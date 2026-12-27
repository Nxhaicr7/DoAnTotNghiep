# Nháp đoạn báo cáo: khảo sát người dùng thử đồ (đặt ngay sau Bảng 3.5 chấm mù cuối)

Số liệu lấy từ `tom_tat.md` (sinh bởi `scripts/tryon_eval/score_survey.py`). Số bảng tạm ghi "Bảng 3.5b", đánh số lại khi chèn.

---

**Khảo sát người dùng.** Chấm mù cuối (Bảng 3.5) chỉ có 3 người chấm. Để kiểm tra thêm cảm nhận của người xem phổ thông, nhóm làm
một khảo sát so sánh cặp bằng Google Form. Khảo sát gồm 15 cặp ảnh lấy từ bộ 142 mẫu của Bảng 3.5, chọn như sau: bỏ đầm; bỏ các cặp
mà hai ảnh gần như giống hệt (dưới 2% điểm ảnh lệch rõ), vì người xem không có gì để so; bỏ ảnh người trông như trẻ vị thành niên;
rồi lấy ngẫu nhiên 8 áo và 7 quần/chân váy với seed cố định. Luật chọn không dựa vào mô hình nào tốt hơn. Mỗi câu hiển thị ảnh người,
ảnh món đồ và hai kết quả A, B. A và B là mô hình gốc và mô hình tinh chỉnh ft3_a07, thứ tự được xáo theo từng câu. Người làm chọn
"A tốt hơn", "B tốt hơn" hoặc "Ngang nhau" và không biết ảnh nào do mô hình nào tạo.

Khảo sát thu được 120 phiếu. Nhóm loại 1 phiếu thử, 1 phiếu của chính người làm đồ án (biết đáp án), 3 phiếu nộp trùng mã sinh viên
(giữ lần nộp đầu) và 6 phiếu chọn "Ngang nhau" ở cả 15 câu. Còn lại 109 người, tức 1.635 lượt chọn.

**Bảng 3.5b.** Khảo sát so sánh cặp, mô hình gốc và ft3_a07 (109 người × 15 cặp ảnh)

| Nhóm | ft3_a07 tốt hơn | Gốc tốt hơn | Ngang nhau | Tỉ lệ chọn ft3_a07, trung bình theo cặp [KTC 95%] | Số cặp ft3_a07 thắng / thua |
|---|---|---|---|---|---|
| Tất cả (15 cặp) | 40% | 27% | 33% | 58% [49–67] | 10 / 5 |
| Áo (8 cặp) | 41% | 23% | 36% | 61% | 5 / 3 |
| Quần, chân váy (7 cặp) | 39% | 31% | 30% | 55% | 5 / 2 |

Tỉ lệ chọn ft3_a07 của một cặp = số người chọn ft3_a07 / số người chọn hẳn một bên (bỏ "Ngang nhau"); cột 5 là trung bình của các cặp.
KTC 95% tính bằng bootstrap lấy lại đồng thời người chấm và cặp ảnh. Kiểm định Wilcoxon chính xác trên tỉ lệ của 15 cặp so với 50%:
p = 0,073. (Gộp mọi lượt thay vì trung bình theo cặp: 60% lượt có chọn nghiêng về ft3_a07.)

**Đọc kết quả.** Người xem nghiêng về ft3_a07 một cách nhất quán: 83/109 người chọn ft3_a07 nhiều hơn mô hình gốc, 18 người ngược lại.
Hướng này khớp với chấm mù cuối (68% so với 63% ảnh "dùng được") và cũng rõ nhất ở áo. Tuy vậy, mức chênh **chưa đạt ý nghĩa thống kê
khi coi cặp ảnh là đơn vị** (p = 0,073, KTC 95% chứa 50%). Lý do là 109 người cùng chấm 15 cặp, nên mức khái quát ra các ảnh khác bị giới
hạn bởi 15 cặp chứ không phải 1.635 lượt chọn. Kết quả phụ thuộc nhiều vào từng cặp. ft3_a07 thắng rõ ở câu 7 (85%) và câu 11 (81%)
nhưng thua rõ ở câu 3 (29%: ống quần short của ft3_a07 rộng và phẳng, không giống phần gấu bo chun của món đồ) và câu 14 (37%). Ở câu 14, ảnh món đồ chụp mặt sau,
nên cả hai mô hình đều dán túi sau và nhãn lên mặt trước; chuyên gia chấm cả hai chỉ 1/3 "dùng được".

**Chất lượng chấm.**
- 33% lượt chọn là "Ngang nhau", dao động 13–61% tùy câu. Nhiều cặp chỉ khác nhau ở chi tiết nhỏ, người xem khó phân biệt.
- Độ đồng thuận giữa người chấm thấp: Fleiss κ = 0,11 (3 nhãn ft3_a07 / gốc / ngang nhau). Đánh giá ảnh thử đồ mang tính chủ quan
  cao, vì vậy kết quả chỉ nên đọc trên tổng nhiều người, không đọc theo từng người.
- Ở các câu có đa số rõ (từ 60% trở lên), mỗi người trung bình đồng ý 70% với đa số của những người còn lại; 9/109 người dưới 50%.
- Không thấy thiên lệch theo vị trí: khi ft3_a07 ở vị trí A, 60% lượt có chọn nghiêng về ft3_a07; ở vị trí B là 59%.
- Không có hai phiếu trùng hệt nhau. Chỉ 2 cặp phiếu gần giống nhau được nộp cách nhau dưới 60 giây; bỏ hai phiếu đó, kết quả gần như
  không đổi (p = 0,083).
- Kết quả không đổi theo cách làm sạch: giữ đủ 120 phiếu cho trung bình 58% (p = 0,095); bỏ thêm 10% người lệch đa số nhất cho 59%
  (p = 0,091). 6 phiếu "Ngang nhau" cả 15 câu không chọn bên nào, nên bỏ chúng không làm thay đổi tỉ lệ chọn ft3_a07.
- So với chấm mù chuyên gia: ở 6 cặp mà chuyên gia chấm hai mô hình khác nhau, khảo sát cùng chiều 4 cặp (câu 5, 7, 9, 11) và ngược
  chiều 2 cặp (câu 6, 8).

**Hạn chế.**
- Đây là mẫu thuận tiện: chủ yếu sinh viên khóa 2026 (theo mã sinh viên), thu trong hai buổi sáng 08/12 và 09/12. Chỉ 9 người mua quần áo
  online thường xuyên, nên mẫu chưa đại diện cho khách hàng mục tiêu.
- Form không có câu kiểm tra mức độ chú ý và không ghi thời gian làm bài.
- 15 cặp là tập con của bộ Bảng 3.5 và đã bỏ các cặp gần như giống hệt. Vì vậy kết quả nói về những ca mà hai mô hình khác nhau thấy
  được, không phải tỉ lệ trên mọi ảnh, và không gồm đầm.
- So sánh cặp chỉ cho biết ảnh nào tốt hơn, không cho biết ảnh có dùng được hay không. Ví dụ ở câu 4, chuyên gia chấm cả hai ảnh 0/3
  "dùng được" nhưng 62% người xem vẫn chọn ft3_a07.
