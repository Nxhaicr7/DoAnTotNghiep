# Bộ ảnh demo thử đồ

Dựng bằng `python3 scripts/data/make_demo_set.py`. Ảnh `.jpg` không vào git (dựng lại bằng script), chỉ file này + `danh_sach.csv`.

**Cách chọn:** các mẫu trong chấm mù cuối mà **cả 3 người chấm** đều đánh giá ảnh của model đồ án (ft3_a07) là "dùng được";
bỏ đầm (web không hỗ trợ). Được 60 mẫu: áo 25, quần dài 17, chân váy 9, quần short 9.

**Cách demo trên web:**
1. Mở `xem_nhanh_<nhóm>.jpg` để chọn mẫu (mỗi hàng: ảnh người | ảnh đồ | kết quả).
2. Mở `link` của sản phẩm trong `danh_sach.csv` (đã đăng nhập), bấm "Thử đồ ảo", tải lên `<id>_nguoi.jpg`.
3. Kết quả trên web trùng với `<id>_ketqua.jpg`: ảnh đồ là đúng ảnh chính của sản phẩm trên web, seed mặc định 42
   (đã kiểm 1 mẫu qua service: lệch 0/255).

**Lưu ý khi trình bày:** đây là những ca tốt nhất đã được chọn lọc, không đại diện cho chất lượng trung bình. Số chính thức là
bảng chấm mù 142 mẫu (68% dùng được, có cả đầm). Ảnh người lấy từ bộ đánh giá Tstars; một số mẫu chân váy dùng ảnh người mẫu
của shop.
