# Kết quả khảo sát Google Form: GỐC vs ft3_a07 (15 cặp ảnh)

Sinh bởi `scripts/tryon_eval/score_survey.py`. Câu hỏi: "ảnh nào trông giống người đó đang mặc đúng món đồ hơn" (A / B / Ngang nhau).
Vị trí A/B của ft3 cố định theo từng câu (đã xáo khi tạo form; ft3 là A ở 6 câu, B ở 9 câu).

## 1. Làm sạch

- Tổng số phiếu: 120
- Loại "dòng thử (không MSV)": 1
- Loại "người biết đáp án": 1
- Loại "Ngang nhau cả 15 câu": 6
- Loại "nộp trùng MSV": 3
- **Còn lại: 109 người** (mua online: Thường xuyên 9, Thỉnh thoảng 54, Hiếm khi 46)

## 2. Theo từng cặp ảnh (sau làm sạch)

| Câu | Loại | Chọn ft3 | Chọn GỐC | Ngang nhau | % ft3 trong phiếu có chọn [Wilson 95%] | Chuyên gia "dùng được" ft3 / GỐC (/3) |
|---|---|---|---|---|---|---|
| 1 | top | 44 | 45 | 20 (18%) | 49% [39–60] | 2 / 2 |
| 2 | pants | 57 | 21 | 31 (28%) | 73% [62–82] | 3 / 3 |
| 3 | pants | 25 | 62 | 22 (20%) | 29% [20–39] | 3 / 3 |
| 4 | pants | 58 | 35 | 16 (15%) | 62% [52–72] | 0 / 0 |
| 5 | top | 54 | 28 | 27 (25%) | 66% [55–75] | 2 / 0 |
| 6 | pants | 50 | 28 | 31 (28%) | 64% [53–74] | 0 / 1 |
| 7 | top | 81 | 14 | 14 (13%) | 85% [77–91] | 3 / 2 |
| 8 | top | 33 | 16 | 60 (55%) | 67% [53–79] | 0 / 1 |
| 9 | pants | 56 | 27 | 26 (24%) | 67% [57–77] | 3 / 2 |
| 10 | top | 22 | 35 | 52 (48%) | 39% [27–52] | 0 / 0 |
| 11 | top | 76 | 18 | 15 (14%) | 81% [72–88] | 2 / 0 |
| 12 | skirt | 23 | 20 | 66 (61%) | 53% [39–67] | 3 / 3 |
| 13 | top | 23 | 25 | 61 (56%) | 48% [34–62] | 2 / 2 |
| 14 | pants | 26 | 45 | 38 (35%) | 37% [26–48] | 1 / 1 |
| 15 | top | 22 | 21 | 66 (61%) | 51% [37–65] | 2 / 2 |

## 3. Tổng hợp

Cột: phân bố ft3 / GỐC / ngang trên mọi phiếu; % ft3 gộp (trong phiếu có chọn) [bootstrap chéo 95%]; trung bình % ft3 của 15 cặp [bootstrap chéo]; số cặp ft3 thắng–thua; **p Wilcoxon chính xác trên 15 cặp (kiểm định chính)**; số người nghiêng ft3–GỐC–hoà (tổng ft3 − GỐC của từng người); p dấu theo người.

| Tập | Người | ft3 / GỐC / ngang | % ft3 gộp | TB theo cặp | Cặp thắng–thua | p (cặp) | Người ft3–GỐC–hoà | p (người) |
|---|---|---|---|---|---|---|---|---|
| Sau làm sạch (chính) | 109 | 40% / 27% / 33% | 60% [50–69] | 58% [49–67] | 10–5 | 0,073 | 83–18–8 | < 0,001 |
| Toàn bộ 120 phiếu | 120 | 38% / 25% / 37% | 60% [49–69] | 58% [49–67] | 9–6 | 0,095 | 87–19–14 | < 0,001 |
| Bỏ thêm 11 người lệch đa số nhất | 98 | 40% / 26% / 34% | 61% [49–72] | 59% [48–69] | 10–4 | 0,091 | 76–14–8 | < 0,001 |
| Chỉ áo (8 cặp) | 109 | 41% / 23% / 36% | 64% | 61% | 5–3 | 0,195 | 71–26–12 | < 0,001 |
| Chỉ quần/chân váy (7 cặp) | 109 | 39% / 31% / 30% | 55% | 55% | 5–2 | 0,469 | 61–41–7 | 0,059 |
| Mua online: Thường xuyên | 9 | 44% / 30% / 26% | 60% | 58% | 7–6 | 0,403 | 8–1–0 | 0,039 |
| Mua online: Thỉnh thoảng | 54 | 42% / 27% / 31% | 61% | 59% | 10–5 | 0,097 | 44–5–5 | < 0,001 |
| Mua online: Hiếm khi | 46 | 36% / 26% / 37% | 58% | 57% | 10–3 | 0,072 | 31–12–3 | 0,005 |

Nhóm con (áo/quần, theo tần suất mua) chỉ để mô tả: 7–8 cặp hoặc ≤ 12 người, không đủ để kết luận riêng.

## 4. Chất lượng chấm

- Tỉ lệ "Ngang nhau": 33% mọi phiếu; theo câu từ 13% đến 61%.
- Độ đồng thuận Fleiss κ (3 nhãn ft3 / GỐC / ngang, 109 người × 15 câu): 0,106 (toàn bộ 120 phiếu: 0,093).
- Đồng ý với đa số của những người còn lại (chỉ câu có đa số rõ ≥ 60%, chỉ phiếu có chọn): trung bình 70%; trung vị theo người 71%; 9 người dưới 50% (mức đoán bừa).
- Vị trí A/B: ft3 ở A → 60% phiếu có chọn nghiêng ft3 (238/397); ft3 ở B → 59% (412/693) → không thấy thiên lệch theo vị trí.
- Dò chép bài: 12 cặp người lệch ≤ 2/15 câu, so với trung bình 2,2 (tối đa 9) nếu mỗi người chọn độc lập theo phân bố từng câu; chuỗi trả lời trùng hệt: 0 người. Trong 12 cặp: 6 cặp nộp ở 2 ngày khác nhau, 10 cặp cả 2 người chọn "Ngang nhau" ≥ 6/15 câu (người hay chọn ngang tự nhiên giống nhau, mô hình độc lập trên không tính) → chỉ 2 cặp nộp cách nhau ≤ 60 giây (r039–r041, r096–r097) là có thể chép; bỏ người nộp sau của mỗi cặp: % ft3 gộp 59%, p (cặp) 0,083.
- So với chấm mù chuyên gia ("dùng được", 3 người): 6 cặp chuyên gia chấm khác nhau giữa 2 model, khảo sát cùng chiều 4/6 (câu 5, 7, 9, 11; ngược: 6, 8). Hai thước đo khác nhau: "dùng được" là tuyệt đối, khảo sát là so sánh.
