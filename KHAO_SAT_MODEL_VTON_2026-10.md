# Khảo sát lại mô hình Thử đồ ảo (cập nhật 11/10/2026)

_Bổ sung cho khảo sát 04/10 (PROJECT_STATUS mục 11). Nguồn: arXiv, GitHub, Hugging Face. Số liệu lấy từ bài báo/README
của từng nhóm, mỗi nhóm đo một kiểu, nên **không so trực tiếp số giữa các bảng**._

## 1. Phát hiện quan trọng nhất

**Trên ảnh đời thường, mô hình sửa ảnh tổng quát (open-weight) đã vượt xa mô hình try-on chuyên dụng.**
Bảng 1 trong bài Tstars-Tryon 1.0 (arXiv 2604.19748, Taobao, 04/2026), chấm trên **chính bộ Tstars-VTON mà phần B
thí nghiệm so sánh của mình đang dùng**, một món đồ, thang 1–10, giám khảo là VLM (không nêu tên):

| Mô hình | Loại | Tổng↑ | Giữ người | Giữ đúng món đồ | Giữ nền | Hợp lý vật lý |
|---|---|---|---|---|---|---|
| FitDiT | try-on chuyên dụng | 5,15 | 6,77 | 4,71 | 8,03 | 3,88 |
| Leffa | try-on chuyên dụng | 6,05 | 8,14 | 4,35 | 8,75 | 6,01 |
| FastFit | try-on chuyên dụng | 6,45 | 9,13 | 4,67 | 8,34 | 6,55 |
| CatVTON | try-on chuyên dụng | 6,66 | 9,34 | 4,01 | 9,47 | 7,96 |
| Qwen-Image-Edit-2511 | sửa ảnh, mở, Apache-2.0 | 8,12 | 9,21 | 6,79 | 9,17 | 8,87 |
| FLUX.2-dev | sửa ảnh, mở, phi thương mại | 8,76 | 9,42 | 7,92 | 9,64 | 8,96 |
| FLUX.2-klein-9B | sửa ảnh, mở, phi thương mại | 8,80 | 9,44 | 8,18 | 9,50 | 8,90 |
| FireRed-Image-Edit-1.1 | sửa ảnh, mở, Apache-2.0 | 8,86 | 9,61 | 7,80 | 9,78 | 9,07 |
| Nano Banana Pro / GPT-Image-2 | đóng | 9,23 / 9,20 | | | | |
| Tstars-Tryon 1.0 | Taobao, **không phát hành trọng số** | 9,37 | 9,89 | 8,83 | 9,86 | 9,24 |

- Điểm "giữ đúng món đồ" của 4 model chuyên dụng chỉ ~4–4,7, các model sửa ảnh ~6,8–8,2.
- **IDM-VTON không có trong bảng.** CatVTON và FastFit (2/3 model mình đang so) đứng cuối.
- Hạn chế: giám khảo là VLM giấu tên, không chia điểm theo loại đồ, không nêu prompt cho model mở, tác giả có lợi ích
  (so với đối thủ). Vì vậy đây là **bằng chứng mạnh để thử**, chưa đủ để chốt.

**Nhưng trên benchmark có ảnh đáp án (paired) thì ngược lại.** Bảng 2 bài PROMO (arXiv 2603.11675), DressCode paired:
Qwen-Image-Edit-2509 zero-shot SSIM 0,837 / LPIPS 0,183, kém xa CatVTON hay IDM-VTON. Lý do: model sửa ảnh vẽ lại cả
ảnh (lệch điểm ảnh ngoài món đồ), SSIM/LPIPS phạt nặng điều đó. → **Chọn chỉ số nào sẽ quyết định ai thắng**; với web
thật, chấm mù ảnh đời thường mới là chỉ số đúng (đúng như quy tắc đã chốt trong `BAO_CAO_SO_SANH_3_MODEL.md`).

## 2. Model try-on chuyên dụng mới (2025–2026) có trọng số

| Model | Nền | Loại đồ | Độ phân giải | Cần mask? | Giấy phép | Đánh giá cho đồ án |
|---|---|---|---|---|---|---|
| **JCo-MVTON** (DAMO, 08/2025) | FLUX.1-dev (12B) | áo / quần / đầm (3 ckpt riêng) | tuỳ chọn | **Không** | Apache-2.0 (nền FLUX dev phi thương mại) | Đáng thử: đủ 3 loại, không mask, nhắm ảnh đời thường |
| **RefTon** (360, CVPR 2026) | FLUX.1-Kontext-dev LoRA | VITON-HD + DressCode | 512×384 và **1024×768** | có chế độ dùng ảnh người gốc | Apache-2.0 | Đáng thử; số liệu chỉ có trong ảnh, chưa đọc được |
| **Layering VTON** (ECCV 2026) | Qwen-Image-Edit LoRA r32 | áo, quần, áo khoác, đầm | 512×896 | **Không** | chưa rõ | Số rất cao (DressCode SSIM 0,948 / LPIPS 0,042 / FID 2,60, hơn FitDiT, CatVTON, IDM-VTON trong bảng của họ); chưa rõ thư mục `weights` có đủ không |
| **FASHN VTON v1.5** (01/2026) | MMDiT 972M, train từ đầu, pixel space | áo / quần / đồ liền | **576×864 (cố định)** | **Không** | Apache-2.0 | Nhẹ, ~5 s/H100, có sẵn parser + DWPose. Không có số liệu benchmark; độ phân giải thấp hơn 1024×768 |
| DeCo-VTON (ECCV 2026) | SD1.5 inpainting | VITON-HD + DressCode | 512 và 1024 | Có | CC BY-NC | Cùng họ CatVTON, nhỉnh hơn Leffa trên VITON-HD 512. Cải tiến nhỏ, cùng điểm yếu ảnh đời thường |
| OrthoTryOn (ECCV 2026) | LongCat-Image-Edit LoRA | chỉ VITON-HD (áo) | 512×384 | – | Apache-2.0 | Loại: chỉ áo, độ phân giải thấp |
| OmniVTON++ | SD/Flux inpainting, không train | áo/quần/váy | 512×384 | Có (nhiều input) | CC BY-NC | Loại: độ phân giải thấp, tiền xử lý nặng |

Không dùng được (không phát hành trọng số hoặc chưa): Tstars-Tryon 1.0, Oxygen-TryOn (trọng số "sắp ra"), WearWow
(2K, Qwen-Image-Edit), Voost (chỉ demo), PROMO, DiT-VTON, FEAT, DirectTryOn.

## 3. Model sửa ảnh tổng quát dùng cho try-on

| Model | Tham số | VRAM (bf16, ước) | Giấy phép | Ghi chú |
|---|---|---|---|---|
| **FLUX.2-klein-4B** | 4B | ~8–13 GB | **Apache-2.0** | Nhẹ nhất, hỗ trợ nhiều ảnh tham chiếu. Không có trong bảng Tstars (chỉ có bản 9B) |
| FLUX.2-klein-9B | 9B | ~20 GB | phi thương mại | 8,80 trên Tstars. Cần kiểm lại bản nào tải được (bản distilled có nguồn nói chỉ qua API) |
| **FireRed-Image-Edit-1.1** | (nền Qwen-Image) | ~30 GB, 4,5 s | Apache-2.0 | Cao nhất trong nhóm mở trên Tstars (8,86); có sẵn luồng try-on nhiều ảnh |
| Qwen-Image-Edit-2511 | 20B | ~40+ GB | Apache-2.0 | 8,12; là nền của Layering VTON / WearWow → fine-tune LoRA khả thi |
| FLUX.2-dev | 32B | rất lớn | phi thương mại | Quá nặng cho web |

Đồ án là phi thương mại → giấy phép NC vẫn dùng được, nhưng Apache-2.0 an toàn hơn khi ghi trong báo cáo.

## 4. Rủi ro khi đổi sang hướng model sửa ảnh

1. **Đổi cả ảnh, không chỉ món đồ**: có thể lệch mặt, tay, nền. Tstars chấm "giữ người" ~9,2–9,6 nên có vẻ ổn, cần tự kiểm.
2. **Khó kiểm soát vùng thay**: không có mask → có thể thay luôn món khác (lỗi mình đã thấy ở CatVTON). Có thể thêm mask
   hoặc dán lại vùng ngoài món đồ (post-process) nếu cần.
3. **Nặng và chậm hơn** (trừ FLUX.2-klein-4B): ảnh hưởng chi phí demo web.
4. **Ngẫu nhiên, phụ thuộc prompt**: cần cố định seed + prompt mẫu để báo cáo tái lập được.
5. **Phần fine-tune của đồ án phải viết lại**: LoRA cho IDM-VTON (đã chuẩn bị ở mục 9) không dùng lại được. Nhưng hướng
   "LoRA trên model sửa ảnh cho try-on" chính là cách Layering VTON / OrthoTryOn / RefTon làm → vẫn có giá trị học thuật
   và dễ trích dẫn.

## 4b. Bổ sung 11/10: tiêu chí NHANH + CHÍNH XÁC + bài báo uy tín

**Tốc độ đã có số đo cùng điều kiện** (FastFit paper Bảng 1: 1 H100, 20 bước, có CFG, trung bình 100 lần):
FastFit 1,16 s · OOTDiffusion 1,93 · FitDiT 2,00 · CatVTON 2,10 · **IDM-VTON 2,76** · Leffa 3,32 · PromptDresser 4,29 ·
Any2AnyTryon 12,19. Số mình tự đo: IDM-VTON 4,46 s ở **30 bước** (H100, batch 1) → khớp với 2,76 s ở 20 bước.
→ IDM-VTON chỉ chậm hơn model nhanh nhất ~1,6 s/ảnh, mà phần A mình đo IDM tốt hơn FastFit ở 77–93% số ảnh.
**Đổi sang FastFit để lấy 1,6 s là không đáng.**

**Tăng tốc mà không đổi model** (rẻ, làm được ngay): giảm 30 → 20 bước (~4,5 → ~2,8 s); chạy tiền xử lý (parsing,
DensePose, pose) **một lần lúc người dùng tải ảnh lên** rồi lưu lại, mỗi lần thử món mới chỉ chạy phần sinh ảnh;
giữ model luôn nạp sẵn trên GPU. Phải đo chất lượng khi giảm bước trên 300 cặp DressCode đã có.

**Bài báo uy tín (đã qua phản biện) có trọng số:**

| Model | Hội nghị | Tốc độ | Ghi chú |
|---|---|---|---|
| IDM-VTON | ECCV 2024 | 2,76 s (20 bước) | đang dùng |
| CatVTON | ICLR 2025 | 2,10 s | kém ở ảnh đời thường (Tstars 6,66) và phần A của mình |
| Leffa | CVPR 2025 | 3,32 s | Tstars 6,05 |
| Any2AnyTryon | ICCV 2025 | 12,19 s | quá chậm |
| **DeCo-VTON** | ECCV 2026 | chưa có số; 860M, tác giả nói bằng model 2 UNet "với nửa chi phí" | 1024×768, có ckpt DressCode (3 loại), CC BY-NC |
| RefTon | CVPR 2026 | chưa có số; nền FLUX.1-Kontext 12B → nhiều khả năng chậm hơn IDM | 1024×768 |
| Layering VTON | ECCV 2026 | chưa có số; nền Qwen-Image-Edit 20B → chậm nếu không dùng bản rút bước | số DressCode cao nhất trong nhóm |
| Mobile-VTON | CVPR 2026 | 0,41B, 2,84 GB; GPU chưa có số | **chỉ áo** → không đủ phạm vi |

Không qua phản biện nhưng đáng chú ý: FastFit (arXiv), JCo-MVTON (arXiv), Tstars-Tryon (arXiv, không có trọng số),
FLUX.2-klein (bản phát hành của BFL, không có bài báo).

**Ứng viên "nhanh + chính xác" mạnh nhất lại không có bài báo hội nghị: FLUX.2-klein-4B** — bản distilled 4 bước
~1,2 s/ảnh trên RTX 5090, 8,4 GB VRAM (đo của ComfyUI), Apache-2.0. Bản 9B cùng họ đạt 8,80 trên Tstars (nhóm đầu bảng),
còn bản 4B chưa ai đo cho try-on. Nếu dùng thì trích dẫn qua bài Tstars-Tryon (bằng chứng hướng model sửa ảnh) + tự đo.

## 4c. Kiểm tra kỹ Mobile-VTON và DeCo-VTON (11/10)

Đã đọc paper, model card, danh sách file trên HF và mã inference.

| | **DeCo-VTON** (ECCV 2026, arXiv 2511.18775) | **Mobile-VTON** (CVPR 2026, arXiv 2603.00947) |
|---|---|---|
| Kiến trúc | SD1.5 inpainting, 1 UNet, **giống hệt CatVTON** (860M); chỉ đổi cách train (bỏ đồ ở nhánh không điều kiện, loss chỉ tính vùng người, neo latent đồ khi suy luận) | Train từ đầu: 2 UNet nhỏ (SnapGen) + DINOv2 + 2 CLIP text encoder, chưng cất từ SD3.5-Large; 0,41B |
| Loại đồ đã train | **Áo / quần / đầm** — một ckpt `DressCode-1024` cho cả 3 | **Chỉ áo** (VITON-HD + DressCode upper). Mã có nhánh lower/dress nhưng model chưa học |
| Đầu vào | ảnh người + mask vùng đồ + ảnh đồ (mask kiểu CatVTON: DensePose + SCHP) | ảnh người + ảnh đồ + **mô tả chữ của món đồ** ("Replace the upper body with ...") — không mask, không pose |
| Độ phân giải | 512×384 và **1024×768** | 1024×768 |
| Tốc độ | 512: **1,3 s, 2,26 GB** (H200, fp16) vs IDM-VTON 6,6 s / 14,6 GB, Leffa 2,7 s. 1024: chưa có số; cùng kiến trúc CatVTON nên ước ~2,1 s ở 20 bước (CatVTON 1024 = 2,10 s trong bảng FastFit) | Điện thoại: ~80 s/ảnh (Snapdragon 8 Gen 5). **Không có số GPU.** 28 bước, CFG 2,5 |
| VRAM | ~2–8 GB → chạy được trên RTX 3090/4090 rẻ | 2,84 GB |
| Chính xác (paired) | DressCode 1024 (bảng của họ): FID **2,22** vs IDM 3,80; nhưng LPIPS 0,051 vs **IDM 0,048**, SSIM 0,911 vs **IDM 0,923**. Theo loại (512), DeCo hơn CatVTON ở cả 3 loại (LPIPS áo 0,031→0,024, quần 0,037→0,029, đầm 0,055→0,043) | VITON-HD LPIPS 0,088 vs IDM 0,102; DressCode-upper 0,053 vs IDM 0,065 |
| Ảnh đời thường | Chỉ ảnh minh hoạ, **không có số** | VITON-HD in-the-wild: LPIPS tốt nhất (0,133) nhưng CLIP-I thua IDM (0,902 vs 0,931) |
| Chấm người | 25 người, 1.500 phiếu: hơn CatVTON ~3,5:1, hơn Leffa ~2:1 (ảnh dataset) | Không có |
| Hạn chế đã biết | Cùng họ CatVTON — họ này đứng cuối trên ảnh đời thường Tstars (6,66) và trong thí nghiệm của mình CatVTON từng sửa lan sang món khác. DeCo nói đã sửa "rò rỉ guidance" nhưng chưa kiểm trên ảnh đời thường | Tác giả thừa nhận **kém với chữ/logo** trên áo |
| Code / trọng số | 4 ckpt (3,4 GB/ckpt), torch 2.8 + CUDA 12.9, có `inference.py`; không có demo cho ảnh tự chọn | Trọng số ~3,7 GB. Script chính thức có lỗi sót lại (`if i >= 4: break` → chỉ chạy 4 batch đầu); không có demo cho ảnh tự chọn |
| Giấy phép | CC BY-NC 4.0 (trọng số) | CC BY-NC-SA 4.0 |

**Đọc toàn văn paper Mobile-VTON (arXiv 2603.00947v4, 8 trang + phụ lục) — các điểm code không cho thấy:**
- Mục tiêu bài là **chạy trên điện thoại + bảo mật ảnh**, không phải tốc độ: ~80 s/ảnh trên NPU, "không giảm bước". Không
  có số GPU. 0,41B tham số nhưng code chạy 28 bước + CFG (mỗi bước chạy 2 lần) → trên server chưa chắc nhanh hơn nhiều.
- Train **từ đầu** (không pretrain), chưng cất từ SD3.5-Large (DMD2) + GAN; 8×A100, 240 epoch, batch 256, chỉ ~27 nghìn cặp
  áo. Bỏ chưng cất thì sập hẳn (FID 10,2 → 113,6). Repo **chỉ có code inference** → không tự mở rộng sang quần/váy được.
- **Không mask** nghĩa là vẽ lại cả ảnh (mặt, nền) — chính tác giả nói vậy → rủi ro đổi mặt người dùng.
- Bài nói "không cần thông tin gì thêm ngoài 2 ảnh", nhưng code lấy **mô tả chữ của món đồ** từ file caption của dataset.
- Ảnh đời thường (Bảng 2, VITON-HD In-the-Wild): so với IDM-VTON — LPIPS 0,133 vs 0,137 (ngang), SSIM 0,867 vs 0,832 (hơn),
  nhưng CLIP-I 0,902 vs **0,931** và FID 12,10 vs **11,37** (thua). Tức là **không hơn IDM-VTON** trên ảnh đời thường.
- Dấu hiệu thiếu cẩn thận: dòng "Ours" của bảng ablation DressCode (Bảng 4) **trùng y hệt** số VITON-HD (0,088 / 0,893 /
  0,833 / 10,211 / 2,023), khác số DressCode ở Bảng 1 (0,053 / 0,935 ...); ghi "FID nhân 100" nhưng giá trị ~10 (vô lý);
  đoạn chữ phụ lục D gán số DressCode cho VITON-HD. CatVTON trong bảng của họ LPIPS 0,161 (VITON-HD) — tệ hơn nhiều so với
  số các bài khác đo ở 1024 (0,097 trong bảng DeCo); ảnh 512 của baseline được phóng lên bằng Real-ESRGAN. Không so với
  Leffa/FitDiT/FastFit, không có chấm người.
- Điểm đáng giữ cho đồ án: phụ lục D — model nhỏ học tốt hơn trên DressCode (ảnh đồng đều) so với VITON-HD (lẫn ảnh kém),
  kể cả khi test trên VITON-HD → **chất lượng dữ liệu quan trọng hơn số lượng**; nên lọc kỹ khi trộn nguồn (VD DeepFashion2
  trung vị 624 px, mục 17 PROJECT_STATUS).

**Kết luận:**
- **Mobile-VTON: LOẠI** khỏi bộ thử (đã đọc toàn văn). Chỉ học áo và không có code train để mở rộng; mục tiêu là điện
  thoại (~80 s/ảnh) chứ không phải nhanh; ảnh đời thường không hơn IDM-VTON; bảng số có lỗi; cần mô tả chữ từng món. Chỉ nên nhắc trong phần tổng quan tài liệu như hướng "model nhẹ chạy trên thiết bị".
- **DeCo-VTON: NÊN THỬ**, vì (1) bài ECCV 2026, đủ 3 loại ở 1024×768; (2) nhẹ (chạy GPU rẻ); (3) **gần như không tốn
  công tích hợp**: `compare_data/dc/catvton/` đã đúng bố cục DressCode mà DeCo đọc (`images/`, `agnostic_masks/`,
  `test_pairs_paired.txt`), và mask ảnh đời thường của CatVTON đã lưu ở `results/compare/wild/catvton/masks/` → dùng lại
  nguyên mask, chỉ đổi model, so sánh công bằng.
- Kỳ vọng thực tế: trên số paired, DeCo **chưa chắc hơn IDM-VTON** (bảng chính họ: IDM tốt hơn ở LPIPS/SSIM). Lợi thế
  chắc chắn của DeCo là **nhẹ và rẻ khi chạy web**; về tốc độ ở 1024 thì chỉ nhanh hơn IDM khoảng 25% (ước 2,1 vs 2,8 s ở
  20 bước), phải tự đo.

## 4d. Đo thật (11/10, GPU máy local RTX 4060 Laptop 8 GB)

**Tốc độ Mobile-VTON (chỉ áo) — cùng GPU, cùng mẫu VITON-HD 05006_00, 1024×768, bf16, CFG 2,5, 5 lần đo sau 1 lần khởi động**
(`scripts/bench/`, kết quả `results/bench_local/`):

| Model | Số bước | Giây/ảnh | Giây/bước | VRAM đỉnh |
|---|---|---|---|---|
| Mobile-VTON | 28 (mặc định) | **21,2** | 0,76 | 5,3 GB |
| Mobile-VTON | 14 | 11,1 | 0,79 | 5,3 GB |
| CatVTON-mix | 50 (mặc định) | 51,7 | 1,03 | 3,8 GB |
| CatVTON-mix | 28 | 29,5 | 1,05 | 3,8 GB |
| CatVTON-mix | 20 | 21,4 | 1,07 | 3,8 GB |
| IDM-VTON | – | không chạy được (cần 16,4 GB) | ước ~1,35 | – |

- Cùng số bước, Mobile-VTON nhanh hơn CatVTON **~1,4 lần**. IDM-VTON ước bằng tỉ lệ IDM/CatVTON = 2,76/2,10 = 1,31 trong
  bảng FastFit (H100, 20 bước) → Mobile-VTON nhanh hơn IDM-VTON **~1,8 lần/bước** (ƯỚC LƯỢNG, tỉ lệ có thể khác giữa GPU).
  Ở thông số mặc định: Mobile 28 bước ≈ 21 s vs IDM 30 bước ≈ ~40 s trên 4060 (ước). Trên H100 tương ứng ~2,4 s vs 4,46 s
  (đo) — ngang FastFit (1,16 s @20 bước), **không phải nhảy vọt**.
- Vì sao không nhanh như "0,41B" gợi ý: **0,41B chỉ là TryonNet**. Tổng tham số nạp thật = **1,78B** (TryonNet 416M +
  GarmentNet 377M + CLIP-G 695M + CLIP-L 124M + DINOv2 87M + VAE 84M). Mỗi bước: GarmentNet chạy lại (đặc trưng phụ thuộc
  bước t nên không cache được) + TryonNet chạy batch 2 (CFG) trên latent ghép đôi chiều cao (người + đồ).
- **Về Hình 1 của paper (0,41B vs CatVTON 0,86B vs IDM 2,99B):** cả hình đếm theo cùng một quy ước — CHỈ mạng khử nhiễu
  chính (TryonNet): CatVTON 0,86B = UNet duy nhất của nó; IDM 2,99B = TryonNet (khớp số 2.991M mình đếm ở decision gate). Quy
  ước này bỏ qua GarmentNet, mà cả IDM (`src/tryon_pipeline.py` dòng 1787, nằm trong vòng lặp dòng 1765) lẫn Mobile-VTON đều
  chạy GarmentNet ở MỌI bước. Đếm phần chạy mỗi bước: Mobile 0,79B (416M + 377M) ≈ CatVTON 0,86B; đếm toàn bộ nạp: Mobile 1,78B
  > CatVTON ~0,94B (UNet + VAE); IDM ~7,0B (bảng hiệu năng bài DeCo). IDM mỗi bước ≈ **5,5B** = TryonNet 2,99B + GarmentNet
  ~2,5B (file `unet` 12 GB và `unet_encoder` 10 GB ở fp32, chia 4 byte/tham số) → so công bằng (cả hai đều tính GarmentNet)
  Mobile nhỏ hơn IDM ~7×/bước, nhưng tốc độ ước chỉ hơn ~1,8× → ít tham số không quy ra nhanh tương ứng. Khớp với số đo: Mobile chỉ nhanh hơn CatVTON 1,36×/bước.
  Chú thích hình và trang 7 viết "with only 415M parameters" như thể là cả model → đó là chỗ gây hiểu nhầm.
  **Bài KHÔNG có chỗ nào nói 0,41B chỉ là TryonNet** và không có bảng tham số theo thành phần. Ba chỗ nhắc số tham số đều
  nói như cả model: chú thích Hình 1 ("Our model, with only 415M parameters"), trang 7 ("Despite its compact size (0.41B
  parameters), MOBILE-VTON…"; "Competing methods typically contain 2–7 times more parameters"). Kết luận "chỉ TryonNet" là
  do nhóm đếm từ checkpoint công bố: `denoiser` (TryonNet) = 415,88M — khớp đúng "415M"; `denoiser_garment` = 377,46M không
  được nhắc ở đâu. Trong khi chính bài nói hai mạng cùng chạy khi suy luận: trang 3 mục 3.1 ("Both GarmentNet and TryonNet
  operate on noisy latent representations… at various diffusion timesteps") và Supp. mục A ("GarmentNet and TryOnNet execute
  in parallel on the NPU").
  **Kiểm chứng lúc inference GarmentNet có chạy không** (`scripts/bench/profile_mobile.py`, RTX 4060, 28 bước, mẫu unpaired
  người 05006 + áo 11001): GarmentNet được gọi **28/28 bước** (code: `tryon_pipeline_full_cat.py` dòng 1365, trong vòng lặp dòng
  1351), chiếm **2,65 s / 18,6 s (14%)**; TryonNet 15,2 s (81%). Thử thay đặc trưng GarmentNet bằng 0: ảnh sai rõ — còn sót cổ tay
  áo đỏ cũ, cổ áo sai dáng, màu lệch (`results/bench_local/mobilevton_bo_garmentnet.jpg`) → GarmentNet bắt buộc khi inference.
  Kể cả bỏ được hẳn GarmentNet thì cũng chỉ nhanh thêm tối đa 14%.
- VRAM 5,3 GB (bf16 trên GPU) chứ không phải 2,84 GB (con số của bài là INT8 trên điện thoại).
- Ảnh ra hợp lệ (`results/bench_local/mobilevton_mau_05006.jpg`); cổ áo bị đổi dáng nhẹ so với ảnh gốc.

**Model dùng mask có tạo lại toàn bộ ảnh không?** — Đo trên 900 ảnh DressCode paired của thí nghiệm mục 19 (so ảnh ra với
ảnh người gốc, chỉ tính vùng NGOÀI mask đã nới 15 px; `results/bench_local/lech_ngoai_mask_dc.json`, hình
`results/compare/figs/lech_ngoai_mask.jpg`):

| Model | Lệch TB ngoài mask (/255) | PSNR ngoài mask | % điểm ảnh lệch > 20 |
|---|---|---|---|
| IDM-VTON | 0,7–1,8 | 35–41 dB | 0,4–1,3% |
| CatVTON-mix | 1,4–2,2 | 36–42 dB | 0,3–1,2% |
| FastFit | **0,03–0,09** | **60–67 dB** | **0%** |

- **IDM-VTON và CatVTON CÓ sinh lại toàn bộ ảnh**: khử nhiễu trên latent của cả ảnh rồi giải mã VAE cả ảnh; vùng ngoài
  mask chỉ được "gợi ý" bằng ảnh đã che, nên gần giống nhưng không giữ nguyên — mất chi tiết vân mịn (VD len đan của áo
  khoác khi chỉ thử quần). Bằng chứng code: IDM `src/tryon_pipeline.py` chỉ trộn latent gốc khi UNet 4 kênh (dòng ~1825),
  UNet của IDM có 13 kênh; `apply_overlay` chỉ chạy khi truyền `padding_mask_crop` (dòng ~1887), mặc định không. CatVTON có
  hàm `repaint()` dán lại nền gốc (`inference.py` dòng 225–236) nhưng **tắt mặc định** (cờ `--repaint`).
- **FastFit dán lại ảnh gốc** ngoài mask (`module/pipeline_fastfit.py` dòng 285–286: `image * mask + (1 - mask) * person`)
  → ngoài mask giữ nguyên tuyệt đối.
- **Khác với model không mask (Mobile-VTON)**: model mask vẫn có ảnh đã che làm khung → ngoài mask chỉ lệch rất nhỏ (~1–2/255).
  Model không mask phải tự quyết định vùng nào đổi → có thể đổi cả dáng (như cổ áo ở mẫu trên), và không dán lại được vì
  không có mask (muốn dán thì lại phải chạy parser → mất ý nghĩa "không mask").
- **Hệ quả cho web:** thêm bước dán lại (repaint) vào IDM-VTON — vài dòng code, gần như 0 giây — để mặt, tóc, nền, món đồ
  khác của người dùng được giữ nguyên 100%.

## 5. Đề xuất

Không mở lại toàn bộ khảo sát. **Thêm 2–3 model vào đúng thí nghiệm so sánh đang chờ chấm mù** (cùng 150 ảnh đời
thường + 300 cặp DressCode, cùng trang chấm mù), rồi chấm một lần cho tất cả:

1. **FireRed-Image-Edit-1.1** — đại diện model sửa ảnh mở mạnh nhất, Apache-2.0.
2. **FLUX.2-klein-4B** — đại diện nhẹ, Apache-2.0, chạy được GPU 24 GB.
3. **JCo-MVTON** — đại diện try-on chuyên dụng thế hệ DiT, không mask, đủ 3 loại.
   (Thay thế: RefTon 1024×768 nếu JCo-MVTON khó chạy.)

Ước tính: 450 ảnh × 3 model trên H100, ~1,5–2,5 h kể cả cài đặt ≈ 4–6 USD.

**Sửa lại theo tiêu chí nhanh (11/10):** bộ thử đổi thành (1) **IDM-VTON 20 bước** (so với 30 bước đã có), (2)
**FLUX.2-klein-4B** distilled 4 bước, (3) **DeCo-VTON 1024** (ECCV 2026). FireRed / JCo-MVTON chỉ thêm nếu cần một mức
trần chất lượng (cả hai ≥ 4 s và ≥ 24 GB). Đo thêm thời gian từng model **chạy riêng** (không song song như lần trước).

**Tiêu chí GO/NO-GO (chấm mù):** nếu model sửa ảnh thắng IDM-VTON rõ ở ảnh đời thường (VD được chọn ≥ 60% số cặp) và
không lỗi đổi mặt/đổi món khác quá ~10% → chuyển model nền; nếu thua hoặc ngang → giữ IDM-VTON, ghi kết quả này vào báo
cáo như bằng chứng đã cân nhắc hướng mới.

## 5b. Bảng xếp hạng ứng viên + kế hoạch chạy thử chọn model (11/10, CHƯA chạy — chờ chốt)

Tiêu chí: có trọng số tải được + làm được cả áo/quần/váy → nhanh → ít VRAM → chất lượng (DC paired + ảnh đời thường) →
bài báo uy tín. Không tìm thấy model try-on mới nào phát hành trọng số trong 09–10/2026 (đã tìm lại 11/10). Đã kiểm trên HF:
mọi ứng viên dưới đây tải được, không cần xin quyền (trừ FLUX.2-klein-9B: tự duyệt).

| Hạng (dự kiến) | Model | Loại | Tốc độ đã biết | VRAM | Chất lượng đã biết | Giấy phép |
|---|---|---|---|---|---|---|
| 1 | IDM-VTON, 20 bước | chuyên dụng, mask | 2,76 s @20 bước H100 (bảng FastFit); 4,46 s @30 (tự đo) | 16,4 GB | tốt nhất DC paired của mình; chưa có điểm Tstars | CC BY-NC-SA |
| 2 | FLUX.2-klein-4B (distilled, 4 bước) | sửa ảnh, không mask | ~1,2 s RTX 5090 (ComfyUI) | ~8–13 GB | bản 9B: 8,80 Tstars; bản 4B chưa ai đo cho try-on | **Apache-2.0** |
| 3 | FastFit-SR-1024 | chuyên dụng, mask, dán lại nền | 1,16 s @20 bước H100 | ~7 GB | DC paired thứ 2; Tstars 6,45 | phi thương mại |
| 4 | DeCo-VTON 1024 (ECCV 2026) | chuyên dụng, mask | ước ~2,1 s @20 bước (kiến trúc CatVTON) | ~4 GB | DC: hơn CatVTON cả 3 loại | CC BY-NC |
| 5 | FLUX.2-klein-9B | sửa ảnh | ~2 s RTX 5090 | ~20 GB | 8,80 Tstars (nhóm đầu) | phi thương mại |
| 6 | FireRed-Image-Edit-1.1 | sửa ảnh | ~4,5 s (tác giả) | ~30 GB | 8,86 Tstars (cao nhất nhóm mở) | Apache-2.0 |
| 7 | FASHN VTON v1.5 | chuyên dụng, không mask, 972M | ~5 s H100 (tác giả) | ? | không có số; ảnh chỉ 576×864 | Apache-2.0 |
| 8 | JCo-MVTON | FLUX.1-dev 12B, không mask | chưa có (ước chậm, ≥10 s) | lớn | có số VITON-HD | Apache (nền FLUX dev NC) |

**Sửa 11/10 (người dùng: ưu tiên nhanh, không cần quá chính xác):** đưa lại **CatVTON-mix** (mốc so sánh, đã cài sẵn ở
máy local) và **Mobile-VTON (chỉ chạy phần áo)** vào lượt đo. Lưu ý từ số đã có: cùng 20 bước trên H100, CatVTON 2,10 s chậm hơn
FastFit 1,16 s; DeCo-VTON cùng kiến trúc/tốc độ với CatVTON nhưng chất lượng cao hơn. Mobile-VTON ước ~1,5 s @20 bước H100
(quy từ tỉ lệ 0,76/1,03 s/bước so với CatVTON đo trên RTX 4060) — điểm cộng thật: KHÔNG cần tiền xử lý mask/pose; điểm trừ: chỉ
có áo → nếu dùng phải chạy 2 model trên web (Mobile cho áo + model khác cho quần/váy).
**Quy tắc chọn sửa lại theo ưu tiên tốc độ:** đo thời gian người dùng thực sự chờ (tiền xử lý + sinh ảnh); chọn model NHANH NHẤT
có tỉ lệ ảnh "dùng được" ≥ 80% khi chấm mù ảnh đời thường (không đổi mặt, đúng món, không sai màu/dáng rõ) ở cả 3 loại.

Loại khỏi lượt chạy: Qwen-Image-Edit-2511 (≥40 GB), RefTon (12B,
chậm), Layering VTON (chưa rõ trọng số), Tstars-Tryon / Oxygen / WearWow / Voost (không có trọng số).

**Giao thức đề xuất:** mỗi model chạy RIÊNG (không song song) trên cùng 1 GPU, model nạp sẵn, batch 1, ảnh 1024×768 (hoặc độ
phân giải gốc của model). Dữ liệu dùng lại: DressCode paired 30 cặp/loại (lấy trong 100 cặp đã chạy → so được với số cũ) +
ảnh đời thường 15/loại (trong 150 ảnh đã có) = 135 mẫu/model. Đo: giây/ảnh tách **tiền xử lý** (mask/pose/parsing) và **sinh
ảnh**; VRAM đỉnh (`torch.cuda.max_memory_allocated`); SSIM/LPIPS trên DC; ảnh đời thường đưa vào trang chấm mù. Thêm cấu hình
"nhanh" (giảm bước) cho model nào cho phép. Viết script + chạy thử ở máy local (RTX 4060 8 GB) cho model nhỏ trước khi thuê GPU.

**Quy tắc chọn (GO/NO-GO):** chọn model NHANH NHẤT trong số model có (a) LPIPS DC không kém IDM-VTON quá 10% ở cả 3 loại, (b)
thắng/hòa IDM-VTON ≥ 45% số cặp chấm mù ảnh đời thường, (c) lỗi đổi mặt/đổi món khác ≤ 10%. Không model nào đạt → giữ
IDM-VTON 20 bước + tối ưu kỹ thuật.

## 5d. Ràng buộc mới: chạy LOCAL 8 GB, vài giây (12/10) — tìm thêm model nhanh/nhẹ + số đo sơ bộ

**Model đã bàn, xét lại với 8 GB:** IDM-VTON (16,4 GB), FLUX.2-klein-9B (~20 GB), FireRed (~30 GB), JCo-MVTON / RefTon /
FitVTON (nền 12B), Qwen-Image-Edit (≥40 GB) → **không chạy được**. FLUX.2-klein-4B chỉ chạy 8 GB khi nén FP8/GGUF + đẩy bớt sang
RAM; các trang hướng dẫn ước **15–30 s/ảnh 1024 trên card 8 GB** (chưa ai đo trên 4060) → khó đạt "vài giây". FASHN v1.5: đo
thật trên 4060 = **41,5 s/ảnh** (30 bước, 576×864) → loại.

**Tìm thêm (12/10), không có model mới nào vừa nhanh, vừa nhẹ, vừa có trọng số, vừa đủ áo/quần/váy:**
- STAR-VTON / VAR-VTON (arXiv 2607.11233, 07/2026): sinh ảnh kiểu tự hồi quy (VAR), tự nhận nhanh hơn diffusion ≥4×; KHÔNG có
  code/trọng số.
- DEFT-VTON (arXiv 2509.13506, CVPR Workshop 2025): train mạng phụ 1,42% tham số + loss nhất quán → 15 bước; KHÔNG có code.
- TAMF-VTON (arXiv 2607.14807): <15 s/ảnh trên RTX 4090 dù nén INT4 → chậm.
- Tstars-Tryon 1.0: ~3,9 s nhờ chưng cất bước + bỏ CFG, nhưng chạy server, KHÔNG có trọng số.
- DM-VTON (ISMAR 2023, nhóm VNU-HCM): học trò MobileNetV2 chưng cất từ FS-VTON, 40 FPS trên T4, 37 MB; code KiseKloset/DM-VTON;
  nhưng đời cũ (không diffusion), chỉ áo, ảnh nhỏ → chỉ đáng nhắc như cực nhanh/cực nhẹ.
- Huhu Try-on Turbo: 8 bước nhờ chưng cất nhất quán, nhưng là sản phẩm đóng.

**Số đo sơ bộ trên RTX 4060 8 GB (chạy thử 4 mẫu DressCode, giây/ảnh = tiền xử lý + sinh ảnh; VRAM đỉnh allocated / reserved):**

| Model | 1024×768, 20 bước | 1024×768, 10 bước | 512×384, 20 bước | 512×384, 10 bước | VRAM |
|---|---|---|---|---|---|
| CatVTON-mix | 0,6 + 18,8 | 0,8 + 9,9 | 0,4 + 3,1 | **0,5 + 1,7** | 4,6 / 6,9 GB |
| DeCo-VTON | (+mask) 21,2 | 11,6 | 3,5 | **2,1** | 4,7 / 6,2 GB (512: 2,6 / 4,8) |
| FastFit-SR-1024 | 1,4 + 15,4 | 0,8 + 8,5 | – | – | 5,9 / **7,8 GB** (sát trần) |
| FASHN v1.5 (30 bước, 576×864) | 41,5 tổng | | | | 3,2 / 5,5 GB |

→ Trên 4060, ảnh 1024×768 tốn ~0,8–1 s **mỗi bước** → "vài giây" chỉ đạt được ở **512×384 với ~10 bước (~2–3 s)**, hoặc
phải **chưng cất bước** (train để model chạy 2–4 bước). Hướng này khớp với "độ chính xác thì train để cải thiện": chọn model nền
SD1.5 nhẹ (DeCo-VTON / CatVTON), fine-tune trên dữ liệu áo/quần/váy + chưng cất bước để giảm số bước.

## 5c. Câu hỏi "chật hay rộng theo size" (11/10)

- Hướng nghiên cứu đang có: **FitVTON** (arXiv 2606.12012, chưa phản biện; LoRA trên FLUX.1-Kontext 12B; size nhập bằng NHÃN
  chữ — 16 mẫu dáng người, "áo dài/ngắn", không nhập số đo cm; có áo/quần/váy; trọng số trên HF; tốc độ không công bố, nền 12B
  → nhiều khả năng chậm). **FIT / Fit-VTO** (Google Research + UW, arXiv 2604.08526): nhập số đo thật nhưng **chưa phát hành**,
  chỉ áo, chỉ phân biệt "rộng" vs "vừa" (chưa tách "chật" vs "rất chật"). SiCo (2408.02803), FitControler (2512.24016),
  "Size Does Matter" (ICCV 2023) là các bài liên quan.
- Kết luận: thử đồ "đúng size" bằng mô hình sinh ảnh **chưa dùng được cho sản phẩm** (chính FASHN nhận định vậy), và là mở
  rộng phạm vi so với 2 đóng góp đã chốt.
- Phương án thực tế: **gợi ý size không cần sinh ảnh** — người dùng nhập chiều cao/cân nặng (hoặc số đo), so với bảng size của
  từng sản phẩm (shop VN đều có) → hiện "S: chật · M: vừa · L: rộng". Cần thêm trường "bảng size" vào cấu trúc dữ liệu sản
  phẩm khi chốt với bạn Vinh. FitVTON chỉ nên là thí nghiệm phụ / "hướng phát triển" nếu còn thời gian.

## Nguồn

- Tstars-Tryon 1.0: https://arxiv.org/abs/2604.19748
- PROMO: https://arxiv.org/abs/2603.11675
- Layering Virtual Try-On: https://arxiv.org/abs/2607.22924 — https://github.com/ChuenFung/Layering-Virtual-Try-On
- OrthoTryOn: https://arxiv.org/abs/2606.27880 — https://github.com/NJU-PCALab/OrthoTryOn
- RefTon: https://github.com/360CVGroup/RefTon — https://huggingface.co/qihoo360/RefVTON
- JCo-MVTON: https://github.com/damo-cv/JCo-MVTON
- FASHN VTON v1.5: https://github.com/fashn-AI/fashn-vton-1.5 — https://fashn.ai/research/vton-1-5
- DeCo-VTON: https://github.com/Levinna/DeCo-VTON
- OmniVTON++: https://github.com/Jerome-Young/OmniVTON-PlusPlus
- Oxygen-TryOn: https://github.com/OxygenVision/Oxygen-TryOn
- WearWow: https://arxiv.org/abs/2607.19923
- Voost: https://github.com/nxnai/Voost
- FLUX.2 klein: https://bfl.ai/blog/flux2-klein-towards-interactive-visual-intelligence — https://blog.comfy.org/p/flux2-klein-4b-fast-local-image-editing
- FireRed-Image-Edit: https://github.com/FireRedTeam/FireRed-Image-Edit
- Danh sách tổng hợp: https://github.com/Zheng-Chong/Awesome-Try-On-Models — https://github.com/minar09/awesome-virtual-try-on
