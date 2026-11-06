# Đặt vấn đề: Bài toán Thử đồ ảo (Virtual Try-On)

_Soạn thảo: 2026-09-29. Dùng số liệu từ `BAO_CAO_BASELINE_VTON.md` (baseline đo ngày 28/09/2026)
và các quyết định phạm vi tại `THIET_KE_AI_SERVICES_BAN_CUOI.md` mục 6, `PROJECT_STATUS.md` mục 2.
**Cập nhật 2026-10-07:** phạm vi mở rộng thành áo + quần + váy (mỗi lần một món), chọn mô hình nền qua thí
nghiệm so sánh 3 mô hình, tạm gác tinh chỉnh trên VITON-HD (theo `PROJECT_STATUS.md` mục 2; `THIET_KE` mục 6
chưa cập nhật phần này).
Nội dung này viết để đưa thẳng vào phần đặt vấn đề của chương giới thiệu bài toán AI trong quyển
báo cáo — có thể chỉnh câu chữ cho khớp văn phong chung của quyển trước khi ghép._

## 1. Bối cảnh và động lực

Thương mại điện tử thời trang phát triển nhanh, nhưng một hạn chế cố hữu của việc mua sắm trực
tuyến là khách hàng không thể trực tiếp thử trang phục trước khi đặt mua. Khách chỉ có thể tham
khảo ảnh chụp trên người mẫu có vóc dáng khác mình, dẫn đến rủi ro sản phẩm không phù hợp về form
dáng khi nhận hàng. Đây là một trong những nguyên nhân chính gây ra tỷ lệ hoàn trả cao ở các sàn
thương mại điện tử thời trang, đồng thời làm giảm sự tự tin của khách hàng khi ra quyết định mua.

Tính năng thử đồ ảo (Virtual Try-On) hướng tới giải quyết trực tiếp hạn chế này: cho phép khách
hàng xem trước hình ảnh minh họa bản thân đang mặc một trang phục cụ thể, chỉ từ một ảnh chụp cá
nhân sẵn có, mà không cần thiết bị chuyên dụng (camera 3D, phòng thử đồ thực tế ảo tại cửa hàng).

## 2. Phát biểu bài toán

- **Đầu vào:** một ảnh người dùng (chụp chính diện, một người, vùng món đồ cần thử không bị che khuất)
  và một ảnh trang phục dạng phẳng/in-shop (product flat-lay, nền sáng, thấy rõ toàn bộ trang
  phục).
- **Đầu ra:** một ảnh tổng hợp mô tả người dùng trong ảnh đầu vào đang mặc đúng trang phục đã
  chọn, đồng thời giữ nguyên các đặc điểm không liên quan đến trang phục (khuôn mặt, tư thế, nền
  ảnh) và giữ đúng đặc trưng của trang phục (họa tiết, màu sắc, kiểu dáng, chất liệu nhìn thấy
  được).
- Về bản chất, đây là bài toán tổng hợp ảnh có điều kiện bởi ảnh (image-conditioned image
  synthesis), khác với bài toán sinh ảnh từ văn bản thông thường ở chỗ mô hình phải bảo toàn danh
  tính người dùng và chi tiết trang phục ở mức độ chính xác cao (pixel-level), không chỉ tạo ra
  một ảnh "hợp lý" theo mô tả chung chung.

## 3. Thách thức kỹ thuật

- **Bảo toàn chi tiết trang phục khi đặt lên dáng người khác:** ảnh trang phục gốc chụp phẳng,
  trong khi ảnh kết quả cần thể hiện trang phục đó ôm theo hình dáng, tư thế của một người cụ thể
  — họa tiết, logo nhỏ, chất liệu vải dễ bị mất hoặc biến dạng trong quá trình này (xem cách
  IDM-VTON xử lý thách thức này mà không cần một bước biến đổi hình học tường minh, mục 4).
- **Biến dạng theo tư thế và che khuất:** trang phục cũ trong ảnh người dùng có thể che một phần
  vùng cần thay thế; tư thế không chuẩn (nghiêng người, tay che thân) làm tăng độ khó.
- **Giữ đúng vùng không liên quan:** khuôn mặt, tay, nền ảnh không được phép bị mô hình sinh sai
  lệch trong quá trình tổng hợp.
- **Chi phí tính toán khi triển khai:** mô hình chất lượng cao thường dựa trên kiến trúc khuếch
  tán (diffusion), đòi hỏi GPU với VRAM lớn và thời gian suy luận không nhỏ, ảnh hưởng trực tiếp
  đến khả năng phục vụ nhiều người dùng đồng thời trong một hệ thống thực tế.

## 4. Hướng tiếp cận đã lựa chọn và cơ sở lựa chọn

Đồ án không huấn luyện mô hình tổng hợp ảnh từ đầu, vì chi phí dữ liệu và tính toán cho việc này
vượt quá phạm vi và thời gian cho phép của một đồ án tốt nghiệp. Thay vào đó, đồ án kế thừa
checkpoint tiền huấn luyện của **IDM-VTON** (Choi et al.) — kiến trúc khuếch tán gồm hai nhánh:
TryonNet xử lý ảnh người và GarmentNet trích xuất đặc trưng chi tiết của trang phục, được hợp nhất
vào TryonNet qua cơ chế self-attention (nối đặc trưng), có thêm IP-Adapter truyền đặc trưng bổ
sung qua cross-attention.

**Về việc không có module warping riêng.** Các model Thử đồ ảo thế hệ trước (VITON, CP-VTON,
VITON-HD, HR-VITON, giai đoạn 2018–2022) xử lý theo hai bước tách rời: (1) một module warping
tường minh — dùng TPS (Thin-Plate Spline) hoặc optical flow — biến đổi hình học ảnh trang phục
phẳng cho khớp vai/ngực/tay theo dáng người, sau đó (2) một mạng GAN ghép ảnh trang phục đã biến
đổi vào ảnh người. IDM-VTON, là một mô hình diffusion, không có bước warping tường minh nào: việc
"đặt" trang phục đúng theo dáng người diễn ra ngầm bên trong các lớp attention — GarmentNet cho
phép mỗi vị trí trên ảnh người tự tìm đặc trưng tương ứng trên ảnh trang phục qua self-attention,
còn IP-Adapter truyền thông tin tổng thể của trang phục qua cross-attention. Điều này được xác
nhận qua mô tả kiến trúc trong công bố gốc (chỉ nhắc đến việc hợp nhất đặc trưng vào lớp
self-attention và cross-attention, không nhắc đến bước warping) và qua mã nguồn chính thức — đoạn
mã liên quan đến "warp" trong file `unet_hacked_garmnet.py` không được gọi trong luồng suy luận.
Đây không chỉ là một chi tiết kỹ thuật cần nắm để trả lời khi bảo vệ, mà còn là một ưu điểm của
kiến trúc: việc không có bước warping tường minh giúp tránh lỗi trang phục bị méo do bước biến đổi
hình học tính sai ở những tư thế khó — một lỗi phổ biến của các phương pháp thế hệ trước.

Để có cơ sở định lượng cho việc lựa chọn kiến trúc nền, nhóm đã đo baseline thực nghiệm trên đủ
2.032 cặp ảnh test của VITON-HD (xem `BAO_CAO_BASELINE_VTON.md`):

| Model | Độ phân giải | SSIM ↑ | LPIPS ↓ | FID ↓ | KID×1000 ↓ | Giây/ảnh | VRAM |
|---|---|---|---|---|---|---|---|
| IDM-VTON (pretrained) | 1024×768 | 0,8631 | 0,1017 | 6,11 | 1,11 | ~5 (không throttle) | 25,6 GB |
| IDM-VTON (pretrained) | 512×384 | 0,8697 | 0,0820 | 6,21 | 1,16 | — | — |
| CatVTON (checkpoint VITON-HD) | 512×384 | 0,8289 | 0,1122 | 11,51 | 7,17 | 1,51 | 7,7 GB |

So sánh cùng độ phân giải, cùng cách tính chỉ số, IDM-VTON cho kết quả tốt hơn CatVTON ở 98,4% số
ảnh theo SSIM và 96,0% số ảnh theo LPIPS, đặc biệt giữ họa tiết và chi tiết nhỏ (logo, hoa văn)
tốt hơn rõ rệt — phù hợp với kỳ vọng lý thuyết vì GarmentNet đưa đặc trưng chi tiết trang phục
trực tiếp vào quá trình tổng hợp. Đánh đổi là IDM-VTON chậm hơn và tốn VRAM hơn CatVTON (7,55 so với
1,51 giây/ảnh; 25,6 so với 7,7 GB). Lưu ý hai con số tốc độ này đo ở hai độ phân giải khác nhau
(IDM-VTON sinh ảnh 1024×768, CatVTON sinh ảnh 512×384 — gấp 4 lần số điểm ảnh), và GPU khi đo bị
quá nhiệt, nên chỉ dùng để thấy xu hướng, chưa phải so sánh tốc độ ngang hàng. Đây là cơ sở thực nghiệm, không chỉ dựa trên công bố của tác giả,
cho việc lựa chọn IDM-VTON làm kiến trúc nền của đồ án đối với áo.

Trọng số IDM-VTON công bố chỉ được huấn luyện trên áo (VITON-HD), trong khi phạm vi đồ án gồm cả quần
và váy. Vì vậy, việc chọn mô hình nền cho quần và váy được kiểm chứng riêng bằng một thí nghiệm so sánh
ba mô hình (IDM-VTON, CatVTON, FastFit) trên cả ba loại đồ. Thí nghiệm có hai phần: tập DressCode có ảnh
đáp án, đo bằng SSIM/LPIPS/FID; và tập ảnh đời thường không có đáp án, đánh giá bằng chấm mù.

Đóng góp nghiên cứu của đồ án không nằm ở việc tích hợp một pipeline có sẵn, mà ở việc **tinh
chỉnh nhẹ** (LoRA) mô hình nền được chọn, nhằm mở rộng sang quần và váy và thu hẹp khoảng cách giữa
ảnh studio dùng để huấn luyện với ảnh người dùng thực tế. Dữ liệu tinh chỉnh được gộp từ nhiều nguồn
có đủ áo, quần và váy (DressCode, DeepFashion2, ViViD, dữ liệu tổng hợp, ảnh sản phẩm của các thương
hiệu thời trang Việt Nam). Tinh chỉnh thêm trên chính VITON-HD được cân nhắc nhưng tạm gác lại: mô
hình nền đã được huấn luyện trên tập này, nên tinh chỉnh thêm khó cải thiện chất lượng trên ảnh thực
tế. Việc triển khai đầy đủ hướng tinh chỉnh phụ thuộc một **decision gate thực nghiệm**: đo VRAM và
thời gian mỗi bước khi huấn luyện thử, đối chiếu với ngân sách thời gian còn lại của đồ án, trước khi
cam kết đầu tư toàn bộ cho hướng này. Decision gate đã cho kết quả khả thi: LoRA cần khoảng 33 GB
VRAM và khoảng 1,3 giờ cho mỗi epoch VITON-HD trên GPU H100. Nếu kết quả cho thấy không khả thi trong thời gian còn lại, đóng góp chuyển
hướng sang phân tích lỗi có hệ thống của mô hình pretrained trên các nhóm sản phẩm mục tiêu — vẫn
là một kết quả thực nghiệm có giá trị báo cáo, không phải một hướng thất bại của đồ án.

## 5. Phạm vi đồ án

- Hỗ trợ ba loại đồ: áo, quần (kể cả chân váy) và váy liền/đầm, **mỗi lần thử một món**. Không thử
  cả bộ, để tránh thời gian xử lý tăng gấp nhiều lần và lỗi cộng dồn qua nhiều lượt sinh ảnh.
- Ảnh đầu vào phải đáp ứng điều kiện: người chụp chính diện, một người duy nhất trong ảnh, vùng
  món đồ cần thử không bị che khuất (với quần và váy cần thấy từ eo xuống chân); ảnh trang phục ở
  dạng phẳng/in-shop.
- Đánh giá định lượng thực hiện trên tập test có ảnh đáp án: VITON-HD cho áo, DressCode cho áo, quần
  và váy (chế độ paired, dùng ảnh gốc làm ground truth để tính SSIM/LPIPS/FID). Đánh giá trên ảnh đời
  thường (không có đáp án) bằng chấm mù. Đánh giá định tính bổ sung bằng phân tích lỗi trên các trường
  hợp khó đã ghi nhận trong quá trình đo baseline: chữ/logo nhỏ bị biến dạng, trang phục nhiều lớp
  (ví dụ cardigan khoác ngoài) bị model bỏ qua lớp ngoài, ảnh chụp từ phía sau khiến model vẽ nhầm
  họa tiết mặt trước lên lưng.
