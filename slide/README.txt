SLIDE BẢO VỆ ĐỒ ÁN (LaTeX Beamer)
- main.tex          : slide chính, 19 trang (bố cục chốt chiều 18/12)
                      Trang 1-12  : Trương Quang Vinh -- bìa, thành viên và nhiệm vụ, mục lục, động lực,
                                    vấn đề, khảo sát, mục tiêu và phạm vi, phân tích yêu cầu (2 trang),
                                    kiến trúc, CSDL, công nghệ và triển khai
                      Trang 13-19 : Nguyễn Xuân Hải -- phương pháp AI (2 trang), kết quả (2 trang),
                                    đánh giá, đóng góp và hạn chế, tổng kết
                      Use Case, kiến trúc, CSDL vẽ bằng TikZ. Câu nối giữa các trang nằm trong \note{...}.
                      Demo làm riêng sau phần thuyết trình, slide không nhắc tới demo.
- phien-ban-cu/     : các bản 15 trang trước đó (sáng và trưa 18/12), để đối chiếu
- main-14-trang.tex : bản 14 trang theo dàn ý thứ hai (có trang giao diện và demo)
- main-28-trang.tex : bản đầy đủ 28 trang, giữ lại để dùng khi trả lời câu hỏi
  (trên Overleaf: Menu > Main document để đổi tệp biên dịch)
- objects.tex       : thư viện mẫu khung (đã Việt hoá, sửa lỗi), không được \input vào main.tex
- images/           : nơi đặt logo và ảnh chụp màn hình, xem images/README.txt
Biên dịch: pdfLaTeX (mặc định Overleaf) hoặc XeLaTeX đều chạy được; chạy 2 lần.
Overleaf: New Project > Upload Project > chọn tệp .zip này.

CẦN LÀM THÊM
1. Ngày bảo vệ trên trang bìa (tìm "TODO" trong main.tex).

Logo công nghệ (images/logo/*.pdf) lấy từ bộ Simple Icons (giấy phép CC0), xem images/logo/LICENSE-simple-icons.md.
