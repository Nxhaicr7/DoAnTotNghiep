# Báo cáo ngắn: So sánh 3 mô hình Thử đồ ảo cho áo, quần và váy

_Thực hiện đêm 05–06/10/2026. Phần B (chấm mù ảnh đời thường) đang chờ chấm, sẽ bổ sung vào mục 3.2 và 5._

## 1. Mục đích

Đây là bước kiểm chứng đã đề xuất ở mục 5.3 báo cáo Tuần 1. Trọng số IDM-VTON của tác giả **chỉ được huấn luyện trên áo**
(VITON-HD), trong khi web cần thử cả áo, quần và váy. Trước khi đầu tư xử lý dữ liệu và tinh chỉnh, nhóm cần biết
mô hình nào làm tốt nhất với từng loại đồ, để không chuẩn bị dữ liệu và huấn luyện cho nhầm mô hình.

So sánh 3 mô hình đã chọn ở mục 5.2: **IDM-VTON** (đang dùng), **CatVTON** (checkpoint `mix`, 1024×768) và
**FastFit-SR-1024**.

## 2. Quá trình chạy

**Dữ liệu** (dựng bằng `scripts/data/make_compare_sets.py`, đã kiểm tra đủ file, đúng kích thước):

| Phần | Dữ liệu | Có ảnh đáp án | Đo bằng |
|---|---|---|---|
| A | DressCode test, ghép đúng món người đang mặc (paired): 100 cặp mỗi loại áo / quần–chân váy / đầm | Có | SSIM, LPIPS, FID |
| B | Ảnh đời thường: 150 mẫu (Tstars-VTON của Taobao 35/loại + VTONQA 15/loại), bỏ ảnh trẻ em, ảnh quá dọc (tỉ lệ < 0,7) và ảnh quá nhỏ (< 512 px) | Không | Chấm mù |

**Cấu hình.** Mỗi mô hình dùng mã nguồn, tiền xử lý và thông số mặc định của chính tác giả. IDM-VTON: 30 bước,
guidance 2,0. CatVTON: 50 bước, guidance 2,5. FastFit: 50 bước, guidance 2,5. Cả 3 sinh ảnh 1024×768.
Ở phần B, mỗi mô hình tự tạo mask từ ảnh gốc bằng pipeline demo của tác giả, giống cách web thật sẽ chạy.
Các chỉ số đều tính bằng cùng một đoạn mã. Chạy trên 1 GPU H100 80 GB (Vast.ai), 3 mô hình chạy song song.

**Sự cố và cách xử lý.**
- Bước kiểm tra import trước khi chạy bắt được lỗi môi trường IDM-VTON thiếu thư viện `av`. Đã bổ sung, chưa tốn giờ GPU.
- Lượt chạy thử phát hiện **mã đánh giá DressCode chính thức của FastFit bị lỗi**: pipeline gọi `.size[1]` trên
  tensor, nên không sinh được ảnh nào. Nhóm viết `scripts/vast/dc_fastfit.py`, vẫn dùng đúng dữ liệu, mask và pose
  chính thức, chỉ đưa ảnh vào theo kiểu demo của tác giả (vốn chạy được).
- 3 mô hình chạy song song làm GPU luôn ở mức 100%, nên mỗi mô hình chậm lại. Tổng thời gian khoảng 2,5 giờ,
  chi phí khoảng 5,5 USD. Vì vậy thời gian mỗi ảnh đo được ở lần này **không phải tốc độ thật** của từng mô hình.

## 3. Kết quả

### 3.1. Phần A: DressCode có ảnh đáp án

| Mô hình | Áo: SSIM↑ / LPIPS↓ | Quần–chân váy: SSIM↑ / LPIPS↓ | Đầm: SSIM↑ / LPIPS↓ | FID↓ (300 ảnh) |
|---|---|---|---|---|
| **IDM-VTON** | 0,9313 / **0,0488** | 0,9113 / **0,0589** | **0,8806 / 0,0901** | **21,82** |
| CatVTON-mix | 0,9215 / 0,0640 | 0,8977 / 0,0832 | 0,8597 / 0,1272 | 26,94 |
| FastFit-SR | **0,9326** / 0,0623 | **0,9203** / 0,0713 | 0,8578 / 0,1283 | 23,67 |

Tỉ lệ ảnh mà IDM-VTON có LPIPS thấp hơn (tốt hơn), so từng cặp ảnh:

| | Áo | Quần–chân váy | Đầm |
|---|---|---|---|
| IDM-VTON tốt hơn CatVTON | 97% | 98% | 96% |
| IDM-VTON tốt hơn FastFit | 82% | 77% | 93% |

KID cho ra số âm vì mỗi nhóm chỉ có 100 ảnh, quá ít cho ước lượng này, nên không dùng. FID với 100–300 ảnh chỉ dùng
để so tương đối giữa các mô hình, không so với số trong các bài báo.

![Ví dụ quần, chân váy, đầm](results/compare/figs/dc_quan_dam_vi_du.jpg)

*Hình 1. Bốn hàng đầu là quần/chân váy, bốn hàng sau là đầm. Hàng 4: CatVTON đổi luôn chiếc áo hai dây đen thành màu be,
dù chỉ được yêu cầu thay chân váy. Hàng 6: CatVTON sinh một mảng xám lạ gần tay.*

![Mẫu đầm tệ nhất của mỗi mô hình](results/compare/figs/dc_dam_lpips_te_nhat_moi_model.jpg)

*Hình 2. Mỗi hàng là mẫu đầm có LPIPS tệ nhất của một mô hình, lần lượt là IDM-VTON, CatVTON, FastFit. Lỗi tệ nhất
của IDM-VTON là họa tiết bị sắp xếp lại. Của CatVTON là **đổi hẳn màu** đầm đen thành vàng. Của FastFit là sai dáng
đuôi váy.*

### 3.2. Phần B: Ảnh đời thường

Cả 3 mô hình đều tự tạo mask và sinh ảnh được cho **150/150 mẫu**, không có lỗi tiền xử lý nào. Chất lượng ảnh
**đang chờ chấm mù**: trang chấm ở `results/compare/blind/index.html`, ẩn tên mô hình, xáo thứ tự.

## 4. Giải thích (các giả thuyết, chưa kiểm chứng riêng)

1. **IDM-VTON làm tốt quần và váy dù chưa học hai loại này.** IDM-VTON dựa trên SDXL, sinh ảnh trực tiếp ở
   1024×768 và có GarmentNet giữ chi tiết đồ. CatVTON và FastFit dựa trên SD1.5 nhỏ hơn. Ngoài ra, khi ghép đúng
   món người đang mặc, mask của IDM được dựng sát theo bản đồ phân vùng có sẵn của DressCode, nên giữ được dáng người
   và dáng đồ gốc. Vì vậy, kết quả này có thể **không giữ nguyên trên ảnh đời thường**, nơi mask phải tự tạo.
2. **CatVTON sửa lan ra ngoài món đồ.** Mask của CatVTON rộng hơn và được làm mờ viền. Mô hình cũng không được báo
   trực tiếp là đang thay loại đồ nào, nên dễ vẽ lại cả vùng xung quanh (áo, màu đầm). Đây là lỗi nặng với web,
   vì người dùng chỉ muốn thay đúng một món.
3. **Kết quả ngược với bảng số liệu trong bài báo FastFit**, nơi IDM-VTON kém ở quần và váy. Bài báo đo theo cách
   ghép đồ khác với đồ người đang mặc (unpaired), trên toàn bộ tập test, với FID. Thí nghiệm này ghép đúng món
   (paired) trên tập con 100 cặp mỗi loại. Hai kết quả không mâu thuẫn trực tiếp, nhưng cho thấy không thể chọn
   mô hình chỉ dựa vào số liệu do tác giả tự công bố.

## 5. Phương án tiếp theo

1. **Chấm mù phần B** (khoảng 45–60 phút, có thể chia cho bạn Vinh chấm cùng). Đây là căn cứ chính, vì sát với web thật.
2. **Quy tắc chọn mô hình** sau khi có điểm chấm:
   - Nếu IDM-VTON **không thua rõ** ở quần và váy trên ảnh đời thường: dùng **một mô hình IDM-VTON cho cả 3 loại**.
     Hệ thống đơn giản nhất, đã có số liệu tự đo, và chỉ cần **tinh chỉnh LoRA thêm quần và váy**.
   - Nếu FastFit **tốt hơn rõ** ở quần/váy: dùng hai mô hình theo loại đồ (IDM cho áo, FastFit cho quần/váy),
     hoặc chuyển hẳn sang FastFit. FastFit nhẹ hơn, nên huấn luyện cũng rẻ hơn.
   - **CatVTON gần như bị loại**, vì thua ở cả 3 loại và có lỗi sửa lan ra ngoài món đồ.
3. Sau khi chốt mô hình: dựng dữ liệu huấn luyện theo đúng định dạng của mô hình đó, từ các nguồn đã tải (DressCode,
   Glance, DeepFashion2, ViViD, Canifa). Trước khi tốn GPU, luôn kiểm tra dữ liệu ở máy local, chạy thử ngắn, và
   huấn luyện thử khoảng 500 bước rồi đánh giá trên **cả ảnh đời thường**.
4. Đo lại tốc độ thật của mô hình được chọn khi chạy riêng một mình. Bổ sung vào báo cáo cùng con số 4,5 giây/ảnh
   đã đo trước đây cho IDM-VTON.

**Dữ liệu và mã nguồn:** kết quả ở `results/compare/` (`dc/metrics_*.json`, `dc/*_per_image.csv`,
`dc/fid_*.json`, `wild/<mô hình>/` gồm ảnh, mask và log). Script ở `scripts/data/make_compare_sets.py`,
`scripts/vast/{setup_all,setup_compare,run_compare,fid_compare}.sh`, `wild_*.py`, `dc_fastfit.py`.
