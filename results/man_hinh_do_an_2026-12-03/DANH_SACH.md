# Ảnh chụp giao diện đồ án — 2026-12-03

Chụp trên laptop với code `fashion_store` main 17d9b752 (cộng 5 file AI chưa commit), cửa sổ 1440×900, dữ liệu mẫu có sẵn.
"Hình 2.x" là số hình use case trong đề cương bản lưu 12-03.

## 1_trien_khai — mục 4.2 Triển khai hệ thống
| Ảnh | Nội dung | Mục |
|---|---|---|
| 00_docker_compose_ps_18_container | 18 container đang chạy | 4.2.3 Bước 3 |
| 01_storefront_8083_trang_chu | Website bán hàng :8083 | 4.2.3 Bước 5 |
| 02_backoffice_8084_dang_nhap_keycloak | Đăng nhập trang quản trị (Keycloak, theme Wearo Backoffice) | 4.2.3 Bước 5 |
| 03_backoffice_8084_cai_dat_otp_lan_dau | Lần đầu đăng nhập phải quét QR bật OTP (mã QR đã vô hiệu) | 4.2.3 Bước 5 |
| 05–07_keycloak_8180_realm_* | Keycloak admin, realm Wearo: Users, Groups, Clients | 4.2.3 Bước 5 |
| 08_swagger_8080_catalog_service | Swagger UI qua cổng API, chọn được 4 service | 4.2.3 Bước 5 |
| 09–10_rabbitmq_15672_* | RabbitMQ 3.13.7: Overview, 31 hàng đợi | 4.2.2 |
| 11–12_minio_9001_* | MinIO: bucket `fashion-media` (16.751 object, 2,1 GiB) | 4.2.2 |
| 13–15_ai_*_docs | Tài liệu API 3 dịch vụ AI (:8001 thử đồ, :8002 tìm kiếm, :8003 chatbot) | 4.2.4 |

## 2_AI — 4 tính năng AI (Chương 3)
| Ảnh | Nội dung | Use case |
|---|---|---|
| 01_tim_kiem_chu_chan_vay_jean_nu | Tìm kiếm thông minh bằng chữ tiếng Việt | Hình 2.4 Tìm kiếm |
| 02_tim_kiem_chu_tieng_anh | Truy vấn tiếng Anh "white linen shirt for men" | Hình 2.4 |
| 03_tim_kiem_bang_anh | Tìm bằng ảnh (ảnh người mẫu áo ba lỗ → đúng sản phẩm) | Hình 2.4 |
| 04_tim_nhanh_ctrl_k | Hộp tìm nhanh Ctrl+K gọi AI | Hình 2.4 |
| 05_san_pham_tuong_tu_va_goi_y_phoi_cung | "Sản phẩm tương tự" + "Gợi ý phối cùng" trên trang sản phẩm | Hình 2.13 Gợi ý sản phẩm |
| 06_thu_do_hop_thoai_tai_anh | Hộp thoại thử đồ ảo trước khi tải ảnh | Thử đồ (UC chưa có trong Chương 2) |
| 07_thu_do_ao_len_nam | Kết quả thử áo len | Thử đồ |
| 08_thu_do_ao_ba_lo_nam | Kết quả thử áo ba lỗ | Thử đồ |
| 09_thu_do_quan_jean_nu | Kết quả thử quần jean | Thử đồ |
| 10_thu_do_chan_vay_nu | Kết quả thử chân váy | Thử đồ |
| 16_thu_do_tu_choi_anh_nhieu_nguoi | Ảnh có 2 người → báo lỗi, không sinh ảnh | Thử đồ (luồng ngoại lệ) |
| 11_chatbot_mo_khung_chat | Khung chat + câu hỏi gợi ý | Hình 2.12 Chatbot |
| 12_chatbot_tu_van_phoi_do | Tư vấn phối đồ kèm thẻ sản phẩm | Hình 2.12 |
| 13_chatbot_goi_y_size | Gợi ý size theo chiều cao/cân nặng | Hình 2.12 |
| 14_chatbot_doc_gio_hang | Đọc giỏ hàng (tài khoản customer@fashion.local) | Hình 2.12 |
| 15_chatbot_chinh_sach_doi_tra | Trả lời chính sách đổi trả | Hình 2.12 |

Ảnh `*_day_du`: chỉ khung chat, đã tạm bỏ giới hạn chiều cao khung lúc chụp để thấy trọn cuộc hội thoại (giao diện thật có thanh cuộn).

## 3_website — website bán hàng (khách hàng)
| Ảnh | Nội dung | Use case |
|---|---|---|
| 01 / 02 | Trang chủ (màn hình đầu / toàn trang) | — |
| 03 / 04 | Danh sách sản phẩm (tất cả / Nữ), bộ lọc | Hình 2.4 Tìm kiếm |
| 05 | Chi tiết sản phẩm | — |
| 06 | Bảng size & tìm size | — |
| 07 | Đánh giá sản phẩm | Hình 2.7 Đánh giá |
| 08 / 09 | Chính sách, Liên hệ | — |
| 10 / 11 | Đăng ký, Đăng nhập (Keycloak) | Hình 2.2 Đăng nhập |
| 12 | Giỏ hàng | Hình 2.11 Giỏ hàng |
| 13 | Thanh toán / đặt hàng (chưa bấm đặt) | Hình 2.9 Đặt hàng, 2.10 Thanh toán online |
| 14 | Hồ sơ cá nhân | — |
| 15 | Sổ địa chỉ | Hình 2.3 Sổ địa chỉ |
| 16 | Đơn hàng của tôi | Hình 2.8 Quản lý đơn hàng |
| 17 / 18 | Chi tiết đơn đang giao / đơn giao không thành công (có lịch sử vận chuyển) | Hình 2.8 |
| 19 | Yêu cầu trả hàng | Hình 2.15 Trả hàng |
| 20 / 21 | Ví Wearo / Nạp tiền (máy này tắt nạp ví: `WALLET_TOP_UP_ENABLED=false`, chưa có khoá payOS) | Hình 2.10 |
| 22 | Sản phẩm yêu thích | — |
| 23 | Thông báo trong ứng dụng | — |

## 4_quan_tri — trang quản trị (:8084, tài khoản admin@fashion.local)
| Ảnh | Nội dung | Use case |
|---|---|---|
| 01 / 01b | Bàn điều hành – thống kê (lọc "Năm nay": 63 đơn, 70,7 tr) | Hình 2.26 Xem thống kê |
| 02 / 03 / 04 | Danh sách sản phẩm / Thêm sản phẩm / Sửa sản phẩm | Hình 2.18 Quản lý sản phẩm |
| 05 / 06 | Tồn kho theo SKU / Chi tiết tồn kho, nhập kho | Hình 2.19 Quản lý tồn kho |
| 07 / 08 / 09 | Đơn hàng / Chi tiết đơn (tạo đơn giao GHN) / Phiếu soạn hàng 3 đơn | Hình 2.20 Quản lý đơn đặt hàng |
| 10 / 11 | Trả hàng & hoàn tiền / Chi tiết yêu cầu trả hàng | Hình 2.21 Quản lý trả hàng |
| 12 | Khuyến mãi & mã giảm giá | Hình 2.22 Quản lý mã giảm giá |
| 13 | Khách hàng | Hình 2.24 Quản lý khách hàng |
| 14 | Nhóm & phân quyền (nhân viên) | Hình 2.25 Quản lý nhân viên |
| 15 | Đánh giá sản phẩm (trả lời, ẩn/hiện) | — |
| 16 | Ví khách hàng | — |
| 17 | Sự cố vận chuyển — ⚠ ĐANG LỖI (xem Lưu ý) | — |
| 18–23 | Danh mục, Thương hiệu, Bảng size, Kích cỡ, Màu sắc, Thuộc tính | Hình 2.18 |
| 24 / 25 | Thư viện ảnh (trống), Nhật ký thao tác (trống) | — |

Trang chủ quản trị sau đăng nhập (mục 4.2.3 Bước 5) dùng ảnh 4_quan_tri/01.

## Lưu ý
- Ảnh 4_quan_tri/17: API trả 200 có dữ liệu, nhưng `IncidentServiceImpl.search` (order-service) không gán `totalElements` → frontend
  `normalizeAdminPage` coi là lỗi. Sửa 1 dòng `.totalElements(page.getTotalElements())` — việc của Vinh.
- Ảnh 1_trien_khai/03: trang OTP không có CSS vì theme Keycloak `backoffice` thiếu template `login-config-totp.ftl`.
- Ảnh MinIO hiện chữ "SILO" vì máy dùng image pgsty/minio (bản fork).
- Thử đồ/tìm bằng ảnh dùng ảnh trong `results/demo_nhanh/` (ca chọn lọc); áo len dùng ảnh mẫu của tryon-service.
