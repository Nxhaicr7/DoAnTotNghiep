// Dựng BAO_CAO_TIEN_DO_TUAN_2_3.docx: cần npm docx@9 (npm install docx), chạy: node scripts/report/build_bao_cao_tuan_2_3.js BAO_CAO_TIEN_DO_TUAN_2_3.docx
// Ảnh minh hoạ: results/bao_cao_tuan23/
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, ImageRun, LevelFormat, BorderStyle,
} = require("docx");

const ROOT = "/home/nxhai/Downloads/DoAnTotNghiep";
const OUT = process.argv[2];
const FONT = "Times New Roman";
const W = 9070; // A4 trừ lề 2,5 cm hai bên

// ---------- helpers ----------
const runs = (t) => (Array.isArray(t) ? t : [t]).map((x) =>
  typeof x === "string" ? new TextRun(x) : new TextRun(x));
const P = (t, o = {}) => new Paragraph({ children: runs(t), spacing: { after: 120 }, alignment: AlignmentType.JUSTIFIED, ...o });
const C = (t, o = {}) => new Paragraph({ children: runs(t), alignment: AlignmentType.CENTER, spacing: { after: 60 }, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)], spacing: { before: 240, after: 120 } });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)], spacing: { before: 180, after: 100 } });
const B = (t) => new Paragraph({ children: runs(t), numbering: { reference: "bul", level: 0 }, spacing: { after: 80 }, alignment: AlignmentType.JUSTIFIED });
const N = (t, ref = "num") => new Paragraph({ children: runs(t), numbering: { reference: ref, level: 0 }, spacing: { after: 80 }, alignment: AlignmentType.JUSTIFIED });
const b = (t) => ({ text: t, bold: true });
const i = (t) => ({ text: t, italics: true });

const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(head, rows, widths, opts = {}) {
  const sum = widths.reduce((a, x) => a + x, 0);
  const cell = (t, w, isHead, bold) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: isHead ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: isHead ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [new TextRun({ text: String(t), bold: isHead || bold, size: 22 })] })],
  });
  return new Table({
    width: { size: sum, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: head.map((h, k) => cell(h, widths[k], true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, k) => cell(c, widths[k], false, opts.boldRow && opts.boldRow(r))) })),
    ],
  });
}
const gap = () => new Paragraph({ children: [], spacing: { after: 60 } });
function img(file, wpx, hpx, caption) {
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: "jpg", data: fs.readFileSync(`${ROOT}/${file}`), transformation: { width: wpx, height: hpx } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
      children: [new TextRun({ text: caption, italics: true, size: 22 })] }),
  ];
}

// ---------- nội dung ----------
const body = [
  C([{ text: "HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG", bold: true }]),
  C([{ text: "KHOA CÔNG NGHỆ THÔNG TIN", bold: true }], { spacing: { after: 240 } }),
  C([{ text: "BÁO CÁO TIẾN ĐỘ ĐỒ ÁN TỐT NGHIỆP — TUẦN 2 VÀ TUẦN 3", bold: true, size: 30 }]),
  C("(05/10/2026 – 18/10/2026)", { spacing: { after: 200 } }),
  P([b("Đề tài: "), "Xây dựng website bán quần áo tích hợp AI hỗ trợ người dùng"], { alignment: AlignmentType.LEFT }),
  P([b("Nhóm: "), "Trương Quang Vinh (B22DCCN906) – Nguyễn Xuân Hải (B22DCCN271)"], { alignment: AlignmentType.LEFT }),
  P([b("Phần báo cáo: "), "Trí tuệ nhân tạo — Nguyễn Xuân Hải (B22DCCN271)"], { alignment: AlignmentType.LEFT }),
  P([b("Ngày báo cáo: "), "19/10/2026"], { alignment: AlignmentType.LEFT }),

  H1("1. Tóm tắt"),
  B([b("Tuần 2: "), "tải và rà soát các bộ dữ liệu thử đồ có đủ áo, quần, váy; chạy so sánh IDM-VTON, CatVTON và FastFit trên DressCode và trên ảnh đời thường; xác định ràng buộc triển khai (website chạy trên laptop GPU 8 GB, thời gian chờ vài giây), khảo sát lại các mô hình 2025–2026 và đo thực tế trên máy triển khai."]),
  B([b("Tuần 3: "), "chấm mù 4 mô hình chạy được trong 8 GB và chốt mô hình nền mới là DeCo-VTON (ECCV 2026); thu thập và tự động ghép cặp dữ liệu huấn luyện đúng miền (thời trang cao cấp châu Á, cả nam và nữ), được 5.465 cặp; xây dựng dịch vụ thử đồ hoàn chỉnh có API; tinh chỉnh DeCo-VTON lần đầu."]),
  B([b("Kết quả chính: "), "DeCo-VTON (512×384, 10 bước) cho ảnh dùng được ở 72% mẫu đời thường (áo 86%, quần 62%, đầm 68%), cao nhất trong 4 ứng viên; chạy khoảng 2,4 giây/ảnh trên RTX 4060 Laptop 8 GB. Bản tinh chỉnh lần đầu giảm nhẹ chỉ số trên DressCode; xem trực tiếp (chưa chấm mù) trên ảnh đời thường thấy có dấu hiệu tốt hơn ở quần và đầm khi đổi dáng đồ nhưng kém bản gốc ở áo, cần chấm mù để kết luận (mục 4.3)."]),
  B([b("Xin ý kiến thầy/cô: "), "việc đổi mô hình nền so với đề cương và phạm vi, cách đánh giá (mục 5)."]),

  H1("2. Công việc so với kế hoạch Tuần 2 (trong báo cáo Tuần 1)"),
  table(["Hạng mục theo kế hoạch", "Trạng thái", "Ghi chú"], [
    ["Thu thập lô ảnh gần thực tế (~30 cặp) để kiểm chứng", "Vượt kế hoạch", "Dùng 150 mẫu ảnh đời thường công khai (Tstars-VTON, VTONQA) — nhiều và đa dạng hơn dự kiến"],
    ["Chạy 3 mô hình, chấm mù, phân tích lỗi", "Hoàn thành", "Mở rộng thêm ứng viên chạy được trong 8 GB (mục 3.3, 4.1)"],
    ["Chọn mô hình cho từng loại đồ, chốt hướng tinh chỉnh", "Hoàn thành", "Một mô hình DeCo-VTON cho cả áo, quần, đầm; đã tinh chỉnh lần 1"],
    ["Thống nhất cấu trúc dữ liệu sản phẩm với bạn Vinh", "Đang làm", "Dữ liệu thu thập đã có tên, loại, giá, ảnh; chờ chốt với phần backend"],
    ["Báo cáo quyển: phần Phương pháp Thử đồ ảo", "Chưa làm", "Dời sang Tuần 4, sau khi chốt mô hình và kết quả tinh chỉnh"],
    ["Phát sinh: dịch vụ thử đồ có API cho website", "Hoàn thành", "Làm trước so với kế hoạch tích hợp (mục 4.3)"],
  ], [3200, 1500, 4370]),

  H1("3. Tuần 2 (05/10 – 11/10/2026)"),
  H2("3.1. Thu thập và rà soát dữ liệu thử đồ cho áo, quần, váy"),
  P("Do mô hình IDM-VTON chỉ được học áo (báo cáo Tuần 1, mục 5.2), em thu thập các bộ dữ liệu có đủ ba loại đồ để đánh giá và làm nguồn huấn luyện. Chỉ tải phần cần dùng của các file lớn (đọc zip từ xa theo từng đoạn), mọi bộ đều được kiểm tra đủ file và mở được ảnh:"),
  table(["Bộ dữ liệu", "Quy mô đã tải", "Đặc điểm, vai trò"], [
    ["DressCode", "Áo 15.363 / quần 8.951 / đầm 29.478 cặp", "Ảnh studio, người mẫu phương Tây; đánh giá có đáp án (paired)"],
    ["Glance VTON-Synthetic", "45.365 cặp train", "Ảnh sinh bằng AI, chỉ áo và quần; nguồn phụ"],
    ["DeepFashion2 (ghép cặp lại)", "39.600 cặp", "Ảnh người châu Á đời thường nhưng độ phân giải thấp"],
    ["Tstars-VTON, VTONQA", "600 + 279 ảnh người", "Ảnh đời thường, nhiều người châu Á; chỉ dùng để đánh giá"],
  ], [2400, 2900, 3770]),

  H2("3.2. So sánh IDM-VTON, CatVTON và FastFit"),
  P("Ba mô hình chạy bằng mã nguồn và tiền xử lý chính thức của từng tác giả, cùng độ phân giải 1024×768, trên cùng danh sách ảnh: (A) 300 cặp DressCode có ảnh đáp án (100 cặp mỗi loại); (B) 150 ảnh đời thường (50 mỗi loại). Kết quả phần A (SSIM ↑ / LPIPS ↓):"),
  table(["Mô hình", "Áo", "Quần / chân váy", "Đầm", "FID ↓"], [
    ["IDM-VTON", "0,9313 / 0,0488", "0,9113 / 0,0589", "0,8806 / 0,0901", "21,82"],
    ["CatVTON-mix", "0,9215 / 0,0640", "0,8977 / 0,0832", "0,8597 / 0,1272", "26,94"],
    ["FastFit-SR", "0,9326 / 0,0623", "0,9203 / 0,0713", "0,8578 / 0,1283", "23,67"],
  ], [1900, 1900, 1900, 1900, 1470]),
  gap(),
  B("IDM-VTON có LPIPS tốt nhất ở cả ba loại dù chưa từng được học quần và đầm. CatVTON có lúc sửa lan ra ngoài món đồ (đổi cả áo khi thử chân váy)."),
  B("Phần B: cả ba mô hình chạy được 150/150 ảnh, không lỗi ở khâu tự tạo mask; kết quả được dùng cho vòng chấm mù ở Tuần 3."),
  B("FID với 300 ảnh chỉ dùng để so sánh tương đối giữa các mô hình."),

  H2("3.3. Ràng buộc triển khai và khảo sát lại mô hình"),
  P([b("Ràng buộc mới: "), "website chạy cục bộ trên laptop RTX 4060 Laptop 8 GB VRAM, thời gian chờ thử đồ mục tiêu vài giây. IDM-VTON cần 16,4 GB nên không thể dùng khi triển khai, dù tốt nhất ở mục 3.2. Việc huấn luyện vẫn có thể thuê GPU; chỉ khâu suy luận phải vừa 8 GB."]),
  P("Em khảo sát lại các mô hình thử đồ công bố năm 2025–2026 có trọng số mở và cài đặt, đo trực tiếp trên máy triển khai. Các ứng viên chạy được trong 8 GB, có đủ áo/quần/đầm hoặc có bài báo hội nghị uy tín:"),
  table(["Mô hình", "Nguồn", "Đặc điểm"], [
    ["DeCo-VTON", "ECCV 2026", "Một U-Net (SD 1.5, 860 triệu tham số), 1 checkpoint cho áo/quần/đầm; 2,3 GB VRAM ở 512×384"],
    ["FastFit-SR", "2025", "Tốt nhất ở số liệu công bố; ~7 GB VRAM ở 1024×768"],
    ["CatVTON-mix", "ICLR 2025", "Đo trên RTX 4060: ~1,05 giây/bước, 3,8 GB ở 1024×768"],
    ["Mobile-VTON", "CVPR 2026", "Đo trên RTX 4060: 0,76 giây/bước, 5,3 GB; nhưng chỉ được huấn luyện cho áo"],
  ], [1800, 1400, 5870]),
  gap(),
  P("Ngoài ra, khi đo lại 900 ảnh DressCode, em thấy IDM-VTON và CatVTON sinh lại cả vùng ngoài món đồ (làm mờ nhẹ chi tiết khuôn mặt, nền). Vì vậy dịch vụ thử đồ sẽ dán lại ảnh gốc ở vùng ngoài món đồ (mục 4.3)."),

  H1("4. Tuần 3 (12/10 – 18/10/2026)"),
  H2("4.1. Chấm mù và chốt mô hình nền: DeCo-VTON"),
  P("Bốn ứng viên chạy trên cùng 150 ảnh đời thường ở cấu hình nhanh (vừa 8 GB). Ảnh được xáo trộn, ẩn tên mô hình; mỗi ảnh chấm “dùng được / không dùng được”. Có 3 lượt chấm độc lập do 3 người chấm (em và hai người được nhờ chấm). Kết quả theo đa số ba lượt:"),
  table(["Mô hình (cấu hình)", "Tất cả", "Áo", "Quần / chân váy", "Đầm"], [
    ["DeCo-VTON 512×384, 10 bước (2,4 s)", "72%", "86%", "62%", "68%"],
    ["FastFit 1024×768, 10 bước (10 s)", "43%", "64%", "24%", "42%"],
    ["CatVTON 512×384, 10 bước (2,0 s)", "19%", "24%", "22%", "12%"],
    ["Mobile-VTON 1024×768, 8 bước (6 s)", "12%", "12%", "–", "–"],
  ], [3670, 1300, 1300, 1500, 1300], { boldRow: (r) => r[0].startsWith("DeCo") }),
  gap(),
  B("Thứ hạng giống nhau ở cả ba lượt chấm (mức khớp giữa các lượt 72–76%). Thời gian đo trên RTX 4060 Laptop. Mobile-VTON chỉ được huấn luyện cho áo nên chỉ chấm phần áo."),
  B([b("Quyết định: "), "chọn DeCo-VTON 512×384, 10 bước làm mô hình nền cho cả áo, quần và đầm (một mô hình duy nhất, nhẹ, nhanh)."]),
  B("Lỗi chính còn lại của DeCo-VTON là khi đổi dáng đồ (váy ↔ quần, ngắn ↔ dài): mô hình bám theo hình dạng món đồ người đang mặc (Hình 1). Đây là mục tiêu của bước tinh chỉnh."),
  ...img("results/bao_cao_tuan23/hinh2_loi_doi_dang.jpg", 420, 336, "Hình 1. Lỗi đổi dáng của DeCo-VTON gốc. Mỗi bộ ba: ảnh người · sản phẩm · kết quả."),

  H2("4.2. Dữ liệu huấn luyện đúng miền: thời trang cao cấp châu Á"),
  P("Nhóm chốt định vị website là thời trang cao cấp, thanh lịch, phong cách châu Á, cho cả nam và nữ. DressCode là người mẫu phương Tây và DeCo-VTON đã được huấn luyện trên chính bộ này, nên huấn luyện thêm trên DressCode hầu như không giúp được ảnh người châu Á. Vì vậy em tự thu thập dữ liệu từ các trang bán hàng có cả ảnh sản phẩm trải phẳng và ảnh người mẫu mặc chính sản phẩm đó:"),
  table(["Nguồn", "Số sản phẩm thu thập", "Số cặp sau lọc"], [
    ["Musinsa (Hàn Quốc; nam và nữ)", "10.669", "2.590"],
    ["29CM (Hàn Quốc; nữ, phong cách quiet luxury)", "14.393", "1.919"],
    ["Aristino (Việt Nam; nam cao cấp)", "1.917", "1.614"],
    ["Các shop Việt Nam khác (Biluxury, Torano, NEM…)", "~3.000", "182"],
    ["Tổng", "", "6.305"],
  ], [5070, 2000, 2000], { boldRow: (r) => r[0] === "Tổng" }),
  gap(),
  P([b("Ghép cặp tự động. "), "Mỗi sản phẩm có 4–10 ảnh lẫn lộn. Em xây dựng quy trình ba lớp:"]),
  N("Phân loại ảnh bằng mạng nhận dạng khớp cơ thể (Keypoint R-CNN): ảnh “người mặc” phải thấy đầu, đủ khớp theo loại đồ và quay mặt trước; ảnh còn lại tách nền để nhận ảnh trải phẳng; ghép ảnh trải phẳng với ảnh người mặc có màu gần nhất."),
  N("Lọc lần hai theo luật: loại ảnh “đồ” có người, ảnh bị cắt, ảnh nhiều người, ảnh quá nhỏ."),
  N("Lọc lần ba bằng mô hình ảnh–văn bản SigLIP: loại ảnh có nhiều món đồ, ảnh cận chất liệu, ảnh “người” thực chất là đồ trải phẳng."),
  P("Kiểm tra bằng mắt các mẫu ngẫu nhiên sau lọc cho thấy tỉ lệ lỗi còn khoảng vài phần trăm. Tập huấn luyện cuối cùng được cân bằng (giới hạn nguồn Aristino vì ảnh na ná nhau, bỏ ảnh cận đồ và đồ nhiều món) và tiền xử lý giống hệt dịch vụ thử đồ:"),
  table(["", "Áo", "Quần / chân váy", "Đầm", "Cộng"], [
    ["Nam", "1.573", "879", "–", "2.452"],
    ["Nữ", "1.369", "1.351", "293", "3.013"],
    ["Tổng", "2.942", "2.230", "293", "5.465"],
  ], [1800, 1800, 1900, 1800, 1770], { boldRow: (r) => r[0] === "Tổng" }),
  gap(),
  ...img("results/bao_cao_tuan23/hinh1_cap_du_lieu.jpg", 600, 267, "Hình 2. Ví dụ cặp dữ liệu sau lọc. Hàng trên: ảnh sản phẩm; hàng dưới: ảnh người mặc chính sản phẩm đó."),
  P("Nhóm đầm hiện còn ít (293 cặp). Em đã thu thập thêm từ 29CM (tổng 40.591 sản phẩm) để bổ sung trong Tuần 4."),

  H2("4.3. Dịch vụ thử đồ và tinh chỉnh DeCo-VTON lần 1"),
  P([b("Dịch vụ thử đồ (đã chạy được đầu–cuối). "), "Người dùng gửi ảnh của mình, ảnh sản phẩm và loại đồ; hệ thống trả về ảnh cùng kích thước ảnh gốc. Các bước: cắt ảnh người về tỉ lệ 3:4; tự tạo mask vùng đồ bằng DensePose và mô hình phân vùng cơ thể SCHP; DeCo-VTON sinh ảnh 512×384 trong 10 bước; dán lại vùng đồ mới lên ảnh gốc ở độ phân giải gốc, nên khuôn mặt, tay và nền giữ nguyên. API (FastAPI): POST /tryon, sẵn sàng bàn giao cho phần backend. Bộ nhớ đỉnh 4,7 GB, vừa GPU 8 GB."]),
  P([b("Tinh chỉnh. "), "Tác giả DeCo-VTON chưa công bố mã huấn luyện, nên em tự viết theo bài báo: tính loss chỉ trên nửa ảnh người (nửa ảnh đồ được thêm nhiễu nhưng không phải mục tiêu khử nhiễu), hiệu chỉnh DREAM (λ = 10), bỏ điều kiện đồ 10% để dùng hướng dẫn không phân loại (CFG), AdamW lr 1e-5. Ngoài ra em thử thêm một kỹ thuật (giả thuyết, sẽ kiểm chứng bằng thí nghiệm bỏ thành phần ở Tuần 4):"]),
  B([b("Tăng cường mask theo dáng đồ (thử nghiệm): "), "với quần và đầm, mask được nới ngẫu nhiên theo một dáng khác (quần/chân váy, ngắn → dài) dựa trên DensePose. Lý do: trong dữ liệu ghép cặp, đồ cũ và đồ mới luôn trùng nhau nên mô hình chưa bao giờ phải vẽ da và nền ở phần mask thừa — đúng lỗi đổi dáng ở mục 4.1."]),
  P("Cấu hình: toàn bộ U-Net (859,5 triệu tham số), 2.000 bước, batch 32 (khoảng 11,7 lượt dữ liệu), khởi tạo từ checkpoint DressCode-512 của tác giả. Huấn luyện trên H100 thuê qua Vast.ai: 1,8 giây/bước, khoảng 1 giờ, 23,7 GB VRAM."),
  P([b("Đánh giá. "), "(a) DressCode 300 cặp có đáp án, dùng mã đánh giá chính thức của DeCo-VTON, cùng cấu hình với dịch vụ:"]),
  table(["Mô hình", "Áo (SSIM / LPIPS)", "Quần (SSIM / LPIPS)", "Đầm (SSIM / LPIPS)"], [
    ["DeCo-VTON gốc", "0,9460 / 0,0208", "0,9307 / 0,0254", "0,8729 / 0,0452"],
    ["Tinh chỉnh lần 1", "0,9441 / 0,0228", "0,9296 / 0,0268", "0,8692 / 0,0475"],
  ], [2470, 2200, 2200, 2200]),
  gap(),
  B("Bản tinh chỉnh kém bản gốc trên DressCode ở cả ba loại (LPIPS tăng khoảng 0,0015–0,0025). Điều này dự đoán trước được vì mô hình bị kéo sang miền ảnh châu Á, nhưng cũng cho thấy mô hình đã “quên” một phần miền DressCode; cần theo dõi và hạn chế ở lần tinh chỉnh sau."),
  B("(b) Ảnh đời thường (150 mẫu của mục 4.1), xem trực tiếp, không chấm mù: trong 36 mẫu mà hai mô hình cho kết quả khác nhau nhiều nhất, bản tinh chỉnh tốt hơn ở 10 mẫu, kém hơn ở 4 mẫu, ngang nhau ở 22 mẫu. Bản tinh chỉnh tốt hơn chủ yếu ở quần và đầm khi đổi dáng và ở độ đúng màu; kém hơn chủ yếu ở áo: khi thử áo cộc tay, mô hình đôi khi giữ lại tay dài của áo đang mặc (Hình 3). Kết quả này chỉ để tham khảo, chưa đủ để kết luận; mô hình chốt cuối sẽ được chấm mù đầy đủ."),
  ...img("results/bao_cao_tuan23/hinh3_goc_vs_ft1.jpg", 600, 296, "Hình 3. Mỗi bộ bốn: ảnh người · sản phẩm · DeCo-VTON gốc · bản tinh chỉnh. Cột trái và hàng đầu cột phải: bản tinh chỉnh tốt hơn (đổi dáng, đúng màu); hai hàng dưới cột phải: bản tinh chỉnh giữ lại tay áo dài khi thử áo cộc."),
  P([b("Hướng dùng hiện tại: "), "bản tinh chỉnh cho quần và đầm, bản gốc cho áo. Lần tinh chỉnh thứ hai (Tuần 4) nhằm có một mô hình tốt hơn ở cả ba loại."]),

  H1("5. Kính mong thầy/cô cho ý kiến"),
  N("Đề cương ghi IDM-VTON là mô hình nền. Do ràng buộc triển khai trên GPU 8 GB và kết quả chấm mù, nhóm đã đổi sang DeCo-VTON (vẫn là mô hình khuếch tán; phần việc của nhóm là tinh chỉnh trên dữ liệu châu Á tự thu thập). Nhóm có cần điều chỉnh đề cương không?", "num2"),
  N("Phạm vi Thử đồ ảo: áo, quần (gồm chân váy) và đầm, mỗi lần một món; không gồm đồ truyền thống (áo dài, kimono…) vì cấu trúc nhiều lớp và thiếu dữ liệu. Phạm vi này có phù hợp không?", "num2"),
  N("Cách đánh giá: chỉ số SSIM/LPIPS trên DressCode (có đáp án) kết hợp chấm mù trên ảnh đời thường. Nhóm có cần thêm người chấm độc lập (ngoài em) để kết quả khách quan hơn không?", "num2"),

  H1("6. Khó khăn và cách xử lý"),
  B("IDM-VTON không chạy được trên GPU 8 GB của máy triển khai: chuyển sang chọn mô hình theo ràng buộc triển khai, đo trực tiếp trên máy thật."),
  B("Mã huấn luyện DeCo-VTON chưa được công bố: tự viết theo bài báo và mã suy luận chính thức; kiểm tra bằng chạy thử và nạp lại checkpoint vào quy trình suy luận chính thức (ảnh từ checkpoint gốc khớp với kết quả chấm mù)."),
  B("Ảnh thu thập từ trang bán hàng rất nhiễu (ảnh cận chi tiết, nhiều món, ảnh lẫn lộn): xử lý bằng quy trình lọc ba lớp tự động, kiểm tra bằng mắt sau mỗi lớp."),
  B("Chi phí GPU hai tuần: khoảng 5,5 USD cho thí nghiệm so sánh 3 mô hình và khoảng 2,3 USD/giờ cho đợt tinh chỉnh (khoảng 1 giờ huấn luyện cộng thời gian đánh giá). Các bước chuẩn bị dữ liệu chạy trên máy cá nhân."),

  H1("7. Kế hoạch Tuần 4 (19/10 – 25/10/2026)"),
  B("Tinh chỉnh lần 2: bổ sung đầm từ dữ liệu 29CM mới, lọc các ảnh áo mặc nhiều lớp (nguyên nhân nghi ngờ của lỗi tay áo); kèm 1–2 thí nghiệm so sánh cho báo cáo (bỏ tăng cường mask; huấn luyện với 25% dữ liệu)."),
  B("Chấm mù đầy đủ mô hình chốt trên ảnh đời thường; đo lại thời gian xử lý trên máy triển khai."),
  B("Bàn giao API thử đồ cho bạn Vinh; thống nhất cấu trúc dữ liệu sản phẩm, dùng dữ liệu đã thu thập làm danh mục sản phẩm của website."),
  B("Bắt đầu tinh chỉnh SigLIP2 cho tìm kiếm và xây dựng bộ truy vấn tiếng Việt."),
  B("Báo cáo quyển: soạn phần Phương pháp của chức năng Thử đồ ảo."),

  H1("8. Tài liệu đính kèm"),
  B("BAO_CAO_SO_SANH_3_MODEL.md — chi tiết thí nghiệm so sánh IDM-VTON, CatVTON, FastFit."),
  B("KHAO_SAT_MODEL_VTON_2026-10.md — khảo sát mô hình 2025–2026 và số đo trên máy triển khai."),
  B("Mã nguồn: services/tryon/ (dịch vụ thử đồ, API), scripts/train/ (chuẩn bị dữ liệu, tinh chỉnh), scripts/data/ (thu thập, ghép cặp, lọc)."),
  B("Thư mục results/ — kết quả chấm mù (blind_v2/), đánh giá bản tinh chỉnh (gate_ft1/), checkpoint và nhật ký huấn luyện (runs/ft1/)."),

  H1("9. Tài liệu tham khảo chính"),
  B("“Rethinking Garment Conditioning in Diffusion-based Virtual Try-On: Decouple, Don't Denoise” (DeCo-VTON), ECCV 2026, arXiv:2511.18775."),
  B("Z. Chong et al., “CatVTON: Concatenation Is All You Need for Virtual Try-On with Diffusion Models”, ICLR 2025, arXiv:2407.15886."),
  B("Z. Chong et al., “FastFit: Accelerating Multi-Reference Virtual Try-On via Cacheable Diffusion Models”, 2025, arXiv:2508.20586."),
  B("Y. Choi et al., “Improving Diffusion Models for Authentic Virtual Try-on in the Wild” (IDM-VTON), ECCV 2024, arXiv:2403.05139."),
  B("Mobile-VTON, CVPR 2026, arXiv:2603.00947."),
  B("D. Morelli et al., “Dress Code: High-Resolution Multi-Category Virtual Try-On”, ECCV 2022, arXiv:2204.08532."),
  B("J. Zhou et al., “DREAM: Diffusion Rectification and Estimation-Adaptive Models”, CVPR 2024, arXiv:2312.00210."),
  B("Tstars-Tryon 1.0 (bộ đánh giá Tstars-VTON), arXiv:2604.19748."),
];

const doc = new Document({
  creator: "Nguyễn Xuân Hải", lastModifiedBy: "Nguyễn Xuân Hải", title: "Báo cáo tiến độ Tuần 2 và Tuần 3",
  styles: {
    default: { document: { run: { font: FONT, size: 26 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "1F3864" }, paragraph: { outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, italics: true, color: "1F3864" }, paragraph: { outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 567, hanging: 283 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 567, hanging: 340 } } } }] },
    { reference: "num2", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 567, hanging: 340 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1418, right: 1418 } } },
    children: body,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("ok", OUT); });
