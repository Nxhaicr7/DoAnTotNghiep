// Dựng BAO_CAO_TIEN_DO_TUAN_4.docx: cần npm docx@9 (npm install docx), chạy: node scripts/report/build_bao_cao_tuan_4.js BAO_CAO_TIEN_DO_TUAN_4.docx
// Ảnh minh hoạ: results/bao_cao_tuan4/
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
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "jpg", data: fs.readFileSync(`${ROOT}/${file}`), transformation: { width: wpx, height: hpx } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
      children: [new TextRun({ text: caption, italics: true, size: 22 })] }),
  ];
}

// ---------- nội dung ----------
const body = [
  C([{ text: "HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG", bold: true }]),
  C([{ text: "KHOA CÔNG NGHỆ THÔNG TIN", bold: true }], { spacing: { after: 240 } }),
  C([{ text: "BÁO CÁO TIẾN ĐỘ ĐỒ ÁN TỐT NGHIỆP — TUẦN 4", bold: true, size: 30 }]),
  C("(19/10/2026 – 29/10/2026, gồm cả các việc đầu Tuần 5)", { spacing: { after: 200 } }),
  P([b("Đề tài: "), "Xây dựng website bán quần áo tích hợp AI hỗ trợ người dùng"], { alignment: AlignmentType.LEFT }),
  P([b("Nhóm: "), "Trương Quang Vinh (B22DCCN906) – Nguyễn Xuân Hải (B22DCCN271)"], { alignment: AlignmentType.LEFT }),
  P([b("Phần báo cáo: "), "Trí tuệ nhân tạo — Nguyễn Xuân Hải (B22DCCN271)"], { alignment: AlignmentType.LEFT }),
  P([b("Ngày báo cáo: "), "29/10/2026"], { alignment: AlignmentType.LEFT }),

  H1("1. Tóm tắt"),
  B([b("Tuần 4 (19/10 – 25/10): "), "tinh chỉnh DeCo-VTON lần 2 với dữ liệu bổ sung (5.919 cặp, đầm tăng từ 293 lên 662) kèm thí nghiệm bỏ tăng cường mask; rà soát lại mã huấn luyện và tìm ra nguyên nhân của lỗi đổi dáng đồ; sửa dịch vụ thử đồ (mask riêng cho quần dài); trộn trọng số để website chỉ dùng một mô hình tinh chỉnh."]),
  B([b("Đầu Tuần 5 (26/10 – 29/10): "), "tinh chỉnh lần 3 có trộn dữ liệu DressCode để giảm “quên”, chốt mô hình của đồ án (gọi là ft3_a07); chấm mù cuối trên 142 mẫu ảnh mới do 3 người chấm."]),
  B([b("Kết quả chính: "), "trong chấm mù cuối, ft3_a07 cho ảnh dùng được ở 68% mẫu so với 63% của DeCo-VTON gốc (áo 79% so với 69%) và không kém bản gốc ở loại đồ nào. Tuy vậy, mức chênh này chưa có ý nghĩa thống kê (p = 0,18; riêng áo p = 0,06). Trên DressCode, ft3_a07 nhỉnh hơn bản gốc ở cả ba loại. Dịch vụ chạy 2,08 giây/ảnh, bộ nhớ đỉnh 4,3 GB trên RTX 4060 Laptop 8 GB."]),
  B([b("Kết quả âm (vẫn ghi lại): "), "tăng cường mask theo dáng đồ (thử ở Tuần 3) không có tác dụng; thêm dữ liệu đầm ở lần 2 không cải thiện rõ."]),

  H1("2. Điều chỉnh so với đề cương"),
  P("Sau khi trao đổi về các câu hỏi ở báo cáo Tuần 2–3, nhóm thống nhất:"),
  N([b("Mô hình nền: "), "đổi IDM-VTON (trong đề cương) sang DeCo-VTON (ECCV 2026). Lý do: IDM-VTON cần 16,4 GB VRAM, không chạy được trên máy triển khai 8 GB; DeCo-VTON đứng đầu vòng chấm mù 4 mô hình ở Tuần 3. Phần việc của nhóm là tinh chỉnh mô hình trên dữ liệu thời trang châu Á tự thu thập."], "num2"),
  N([b("Phạm vi: "), "quần áo cao cấp phong cách châu Á, cho cả nam và nữ. Chức năng thử đồ hỗ trợ áo, quần dài, chân váy, quần short và đầm, mỗi lần một món; không gồm đồ truyền thống. Đồ án ghi rõ chỉ huấn luyện và hỗ trợ các loại đồ này. Ảnh người dùng nên đứng thẳng, thấy toàn thân khi thử quần và đầm (lý do ở mục 5.3)."], "num2"),
  N([b("Đánh giá: "), "ở các mốc trung gian dùng chỉ số tự động (DressCode có đáp án, cổng kiểm tra lỗi tự động); chỉ ở mốc chốt mô hình mới tổ chức chấm mù nhiều người."], "num2"),

  H1("3. Công việc so với kế hoạch Tuần 4 (trong báo cáo Tuần 2–3)"),
  table(["Hạng mục theo kế hoạch", "Trạng thái", "Ghi chú"], [
    ["Tinh chỉnh lần 2: bổ sung đầm, lọc ảnh áo mặc nhiều lớp", "Hoàn thành", "Đầm 293 → 662 cặp. Ảnh áo mặc nhiều lớp chỉ khoảng 1% áo cộc, nên không phải nguyên nhân chính của lỗi tay áo"],
    ["Thí nghiệm bỏ tăng cường mask", "Hoàn thành", "Không thay đổi kết quả (mục 4.2)"],
    ["Thí nghiệm huấn luyện với 25% dữ liệu", "Không làm", "Thay bằng thí nghiệm có/không trộn DressCode (mục 5.1), trả lời câu hỏi quan trọng hơn là mô hình có bị “quên” không"],
    ["Chấm mù mô hình chốt; đo lại thời gian", "Hoàn thành", "142 mẫu, 3 người chấm (mục 5.2); 2,08 giây/ảnh (mục 6)"],
    ["Bàn giao API cho bạn Vinh; thống nhất dữ liệu sản phẩm", "Đang làm", "API đã thêm trường loại và độ dài đồ; chờ chốt cấu trúc dữ liệu sản phẩm"],
    ["Tinh chỉnh SigLIP2, bộ truy vấn tiếng Việt", "Chưa làm", "Dời sang Tuần 5–6; hiện mới có thử nghiệm zero-shot"],
    ["Báo cáo quyển: phần Phương pháp Thử đồ ảo", "Chưa làm", "Làm sau khi chốt mô hình (đã chốt 26/10)"],
  ], [3200, 1500, 4370]),

  H1("4. Tuần 4 (19/10 – 25/10/2026)"),
  H2("4.1. Dữ liệu tinh chỉnh lần 2 và cổng kiểm tra tự động"),
  P("Dữ liệu 29CM thu thập thêm (tổng 40.591 sản phẩm) qua cùng quy trình ghép cặp và lọc cho 6.043 cặp (trước là 1.919). Em lọc thêm ảnh “đồ” thực chất là ảnh người cắt từ eo hoặc trang chữ hướng dẫn (bỏ 228 cặp). Tập huấn luyện lần 2 có 5.919 cặp; kiểm tra ngẫu nhiên 48 cặp thấy khoảng 3 cặp lỗi (~6%), đều là lỗi lẻ nên không lọc tiếp:"),
  table(["", "Áo", "Quần dài", "Chân váy", "Short", "Đầm", "Cộng"], [
    ["Nam", "1.553", "866", "–", "–", "–", "2.419"],
    ["Nữ", "1.194", "1.194", "381", "69", "662", "3.500"],
    ["Tổng", "2.747", "2.060", "381", "69", "662", "5.919"],
  ], [1270, 1300, 1300, 1300, 1300, 1300, 1300], { boldRow: (r) => r[0] === "Tổng" }),
  gap(),
  P([b("Cổng kiểm tra tự động. "), "Để so các bản tinh chỉnh mà không cần người chấm mỗi lần, em dùng DensePose và SCHP đo hai lỗi đã thấy ở Tuần 3 trên bộ 150 ảnh đời thường: (1) còn tay áo dài khi thử áo cộc (21 mẫu); (2) lộ chân trần khi thử quần dài (14 mẫu). Tiêu chí đặt trước khi huấn luyện: bản mới không được nhiều lỗi hơn bản gốc. Mọi ca bị đánh dấu đều được xem lại bằng mắt vì cách đo có thể báo nhầm (ví dụ quần màu sáng bị nhận là da)."]),

  H2("4.2. Tinh chỉnh lần 2 (ft2) và thí nghiệm bỏ tăng cường mask"),
  P("ft2 giữ nguyên cấu hình lần 1 (khởi tạo từ checkpoint gốc, 2.000 bước, batch 32, lr 1e-5), chỉ đổi dữ liệu. Thí nghiệm đối chứng chạy cùng dữ liệu nhưng tắt tăng cường mask theo dáng đồ. Huấn luyện trên RTX PRO 6000 96 GB thuê qua Vast.ai, 2,83 giây/bước."),
  table(["Mô hình", "Còn tay áo dài (/21)", "Lộ chân trần (/14)"], [
    ["DeCo-VTON gốc", "0", "1"],
    ["Tinh chỉnh lần 1 (ft1)", "2", "3"],
    ["Tinh chỉnh lần 2 (ft2)", "1 (thêm 1 ca báo nhầm)", "2"],
    ["ft2, tắt tăng cường mask", "giống hệt ft2", "giống hệt ft2"],
  ], [3670, 2700, 2700]),
  gap(),
  B("ft2 không qua cổng: vẫn nhiều lỗi hơn bản gốc ở áo và quần dài (mẫu nhỏ, chênh 1 ca có thể là nhiễu). Ở đầm và chân váy, ft2 ngang ft1. Trên DressCode, ft2 vẫn kém bản gốc (bảng ở mục 5.1)."),
  B([b("Kết quả âm: "), "tắt tăng cường mask theo dáng đồ cho kết quả giống hệt, tức kỹ thuật thử nghiệm ở Tuần 3 không có tác dụng. Từ lần 3 em bỏ kỹ thuật này."]),

  H2("4.3. Rà soát nguyên nhân: mã huấn luyện đúng, giới hạn nằm ở cách huấn luyện theo cặp"),
  P("Vì hai lần tinh chỉnh đều không sửa được lỗi đổi dáng, em rà lại toàn bộ mã huấn luyện tự viết:"),
  B([b("Đối chiếu: "), "từng công thức trong bài báo DeCo-VTON (đầu vào 9 kênh, nửa ảnh đồ thêm nhiễu cùng bước t, bỏ điều kiện đồ 10%, loss chỉ trên nửa ảnh người, hệ số DREAM) và mã suy luận chính thức đều khớp. Khác bài báo chỉ ở batch (32 so với 128) và số bước (2.000 so với 32.000, vì khởi tạo từ checkpoint đã huấn luyện)."]),
  B([b("Kiểm tra thực nghiệm: "), "checkpoint gốc cho loss trên DressCode (0,027) thấp hơn trên ảnh thu thập (0,047), đúng như dự đoán vì DressCode là miền huấn luyện gốc; đổi cách ghép nửa ảnh đồ theo các kiểu khác đều làm loss tăng, nên cách ghép trong mã khớp với cách checkpoint được huấn luyện. Sau ft2, loss trong vùng mask giảm cả trên DressCode test (0,109 → 0,098) lẫn ảnh thu thập (0,133 → 0,109): huấn luyện có tác dụng với đúng mục tiêu của nó."]),
  B([b("Nguyên nhân lỗi: "), "mọi ca hỏng khi thử quần dài đều là người đang mặc đồ ngắn (quần short, váy, tất cao, bốt). Trong dữ liệu ghép cặp, đồ cũ và đồ mới luôn là một, nên mô hình học được rằng món đồ kết thúc ở chỗ lộ da ngoài mask. Vì vậy nó không học được việc đổi độ dài (ngắn → dài). Ngoài ra, bộ tạo mask tự động giữ nguyên tất, giày, bốt, nên mask dừng ở đầu gối."]),
  P("Đây là giới hạn chung của cách huấn luyện theo cặp, không phải lỗi cài đặt. Muốn sửa tận gốc cần dữ liệu cặp chéo loại đồ (hướng của CrossVTON, BooW-VTON), vượt quá thời gian của đồ án; nhóm ghi nhận là hạn chế."),

  H2("4.4. Cải thiện không cần huấn luyện: mask riêng cho quần dài"),
  P("Khi sản phẩm là quần dài, dịch vụ nới mask xuống tới mắt cá chân theo DensePose (gồm cả vùng tất, bốt). Kiểm tra trên 14 ca quần dài, mỗi ca 3 seed, xem trực tiếp (không mù): tốt hơn ổn định ở 4 ca (người đang mặc đồ ngắn thử quần dài), kém hơn ở 1 ca (người đang giơ chân cao, Hình 1, cặp cuối), 1 ca giày bị đổi màu nhẹ; các ca còn lại như nhau. Số ca nhỏ, nên đây chỉ là bằng chứng sơ bộ. Chấm mù cuối dùng mask này cho cả hai mô hình, nên không đo riêng tác dụng của mask."),
  ...img("results/bao_cao_tuan4/hinh1_mask_quan_dai.jpg", 560, 367, "Hình 1. Thử quần dài trên ảnh đời thường (bộ 150 mẫu, seed 42). Mỗi cặp: mask mặc định · mask quần dài. Ba cặp đầu: mask quần dài vẽ đủ ống quần; cặp cuối (người giơ chân cao): mask quần dài làm kết quả kém hơn."),
  B("API thêm hai trường tuỳ chọn: loại (quần/chân váy/đầm) và độ dài (ngắn/ngang gối/quá gối/dài). Hai trường này lấy thẳng từ tên và danh mục sản phẩm, không cần AI sinh."),
  B("Thử thêm 20 bước khử nhiễu và tạo mask ở độ phân giải gốc: không thấy cải thiện có hệ thống, trong khi chậm hơn (20 bước chậm hơn ~70%). Giữ 10 bước."),

  H2("4.5. Một mô hình duy nhất bằng trộn trọng số"),
  P("Website cần một mô hình tinh chỉnh duy nhất của đồ án cho cả ba loại đồ. Em dùng cách trộn trọng số (WiSE-FT): W = W_gốc + α·(W_tinh_chỉnh − W_gốc), với α = 0,7 (gọi là a07), giữ 70% phần học thêm. Cách này không cần huấn luyện lại. Bản a07 của ft2 qua cổng tay áo (0/21) và, khi dùng mask quần dài, không còn ca lộ chân trần (0/14); trên DressCode gần ngang bản gốc. Vì α được chọn trên chính 150 mẫu đời thường nên có thiên lệch chọn; do đó chấm mù cuối dùng bộ ảnh mới hoàn toàn (mục 5.2)."),

  H1("5. Đầu Tuần 5 (26/10 – 29/10/2026)"),
  H2("5.1. Tinh chỉnh lần 3 (ft3) và chốt mô hình"),
  P("ft3 giống hệt ft2, chỉ thêm 2.000 cặp từ tập huấn luyện DressCode (áo 700, quần 700, đầm 600), chiếm khoảng 25% mỗi batch, nhằm giảm việc mô hình “quên” miền gốc. Sau đó trộn trọng số α = 0,7 như mục 4.5, được ft3_a07. Huấn luyện trên RTX PRO 6000, 2,95 giây/bước. Kết quả DressCode 300 cặp có đáp án (SSIM ↑ / LPIPS ↓, cùng cấu hình dịch vụ):"),
  table(["Mô hình", "Áo", "Quần", "Đầm"], [
    ["DeCo-VTON gốc", "0,9460 / 0,0210", "0,9304 / 0,0255", "0,8732 / 0,0451"],
    ["ft2", "0,9441 / 0,0230", "0,9305 / 0,0271", "0,8693 / 0,0484"],
    ["a07 (từ ft2)", "0,9456 / 0,0219", "0,9326 / 0,0255", "0,8722 / 0,0461"],
    ["ft3 (có trộn DressCode)", "0,9455 / 0,0212", "0,9311 / 0,0255", "0,8723 / 0,0453"],
    ["ft3_a07 (mô hình chốt)", "0,9463 / 0,0209", "0,9319 / 0,0251", "0,8737 / 0,0443"],
  ], [2770, 2100, 2100, 2100], { boldRow: (r) => r[0].startsWith("ft3_a07") }),
  gap(),
  B([b("Thí nghiệm có/không trộn DressCode (ft3 so với ft2, chỉ khác dữ liệu): "), "trộn DressCode gần như xoá hết phần “quên”; ft3 chưa trộn trọng số đã xấp xỉ bản gốc."]),
  B("Cổng tự động: ft3_a07 không còn ca tay áo dài (0/21) và không còn ca lộ chân trần (0/14), kể cả khi không dùng mask quần dài."),
  B([b("Quyết định: "), "theo tiêu chí đặt trước (qua cổng, DressCode không kém, ảnh đời thường không kém a07), chọn ft3_a07 làm mô hình của đồ án."]),

  H2("5.2. Chấm mù cuối: DeCo-VTON gốc và ft3_a07"),
  P([b("Bộ ảnh mới, 142 mẫu, không trùng 150 mẫu dùng để chọn mô hình. "), "Sản phẩm là các sản phẩm đã giữ riêng từ trước, chưa từng dùng để huấn luyện (cộng thêm ảnh đầm trải phẳng của Tstars vì dữ liệu thu thập có rất ít đầm chưa dùng). Ảnh người lấy từ Tstars (ảnh đời thường), cùng giới tính với sản phẩm, quay mặt trước; với quần và đầm phải đứng thẳng; với chân váy và short phải lộ ống chân. Khi hết ảnh Tstars hợp lệ thì dùng ảnh người mẫu của shop (8 mẫu chân váy). Bộ ghép được chọn hoàn toàn bằng luật tự động, cố định trước khi sinh ảnh; những ca không tìm được người phù hợp thì bỏ, không nới luật."]),
  P([b("Cách chấm. "), "Mỗi mẫu gồm ảnh người, ảnh sản phẩm và hai kết quả A/B (gốc và ft3_a07, thứ tự ngẫu nhiên từng mẫu, ẩn tên). Hai bên chạy đúng quy trình của dịch vụ, chỉ khác checkpoint. Mỗi ảnh được chấm “dùng được / không dùng được”; ba người chấm (em, bạn Vinh và một người ngoài nhóm), một ảnh tính là dùng được khi ít nhất 2/3 người chấm như vậy. Ngoặc vuông là khoảng tin cậy 95% (Wilson); p là kiểm định McNemar chính xác trên các mẫu hai mô hình cho kết quả khác nhau."]),
  table(["Nhóm (số mẫu)", "Gốc", "ft3_a07", "Chỉ gốc dùng được", "Chỉ ft3_a07 dùng được", "p"], [
    ["Tất cả (142)", "63% [55–71]", "68% [60–75]", "4", "10", "0,18"],
    ["Áo (48)", "69% [55–80]", "79% [66–88]", "0", "5", "0,06"],
    ["Quần dài (30)", "67% [49–81]", "67% [49–81]", "1", "1", "1,00"],
    ["Chân váy (19)", "63% [41–81]", "68% [46–85]", "0", "1", "1,00"],
    ["Quần short (14)", "64% [39–84]", "64% [39–84]", "0", "0", "1,00"],
    ["Đầm (31)", "52% [35–68]", "52% [35–68]", "3", "3", "1,00"],
  ], [1870, 1500, 1500, 1500, 1700, 1000], { boldRow: (r) => r[0].startsWith("Tất cả") }),
  gap(),
  B("Từng người chấm đều cho ft3_a07 nhiều ảnh dùng được hơn (106 → 113, 85 → 89, 81 → 86 trên 142). Ba người chấm giống hệt nhau ở 62% số ảnh."),
  B([b("Kết luận: "), "ft3_a07 không kém bản gốc ở loại đồ nào và tốt hơn rõ nhất ở áo, nhưng với 142 mẫu, mức chênh chưa có ý nghĩa thống kê. Nhóm ghi là “cải thiện nhất quán, chưa đạt mức ý nghĩa thống kê”."]),
  B("Không so trực tiếp với con số 72% ở Tuần 3: bộ ảnh khác và khó hơn (sản phẩm thật của shop, có cặp đổi loại đồ, luật chọn ảnh khác)."),
  B([b("Điểm yếu: "), "đầm chỉ dùng được 52% ở cả hai mô hình; nguyên nhân chưa được phân tích kỹ (Hình 3, hàng dưới là một ví dụ)."]),
  ...img("results/bao_cao_tuan4/hinh2_chammu_ft3_thang.jpg", 420, 556, "Hình 2. Chấm mù cuối: các mẫu chỉ ft3_a07 được chấm dùng được. Mỗi hàng: ảnh người · sản phẩm · DeCo-VTON gốc · ft3_a07."),
  ...img("results/bao_cao_tuan4/hinh3_chammu_goc_thang.jpg", 480, 315, "Hình 3. Chấm mù cuối: các mẫu chỉ bản gốc được chấm dùng được. Mỗi hàng: ảnh người · sản phẩm · DeCo-VTON gốc · ft3_a07. Hàng dưới: ft3_a07 thêm tay áo dài và xẻ tà không có ở sản phẩm."),

  H2("5.3. Hạn chế đã biết (đưa vào báo cáo quyển)"),
  B("Đổi sang đồ ngắn hơn (người đang mặc quần dài thử chân váy hoặc short): mô hình không xoá được đồ cũ. Khuyến nghị dùng ảnh đang mặc đồ ngắn hoặc váy khi thử chân váy, short."),
  B("Tư thế khó: theo vòng chấm mù Tuần 3 (bản gốc), quần và chân váy dùng được 68% khi người đứng thẳng nhưng chỉ 47% khi ngồi, ngồi xổm, bắt chéo chân; đầm 81% so với 46%. Giới hạn loại đồ hầu như không đổi kết quả, còn giới hạn ảnh người thì có tác dụng lớn, nên phạm vi được đặt theo điều kiện ảnh (mục 2)."),
  B("Ảnh sản phẩm là ảnh người mẫu mặc: mô hình có lúc chép cả áo của người mẫu. Website nên dùng ảnh sản phẩm trải phẳng."),

  H1("6. Dịch vụ thử đồ hiện tại"),
  B("Mô hình: ft3_a07 (một checkpoint cho áo, quần, chân váy, short, đầm), 512×384, 10 bước, dán lại kết quả lên ảnh gốc ở độ phân giải đầy đủ."),
  B("Tốc độ trên RTX 4060 Laptop 8 GB: 2,08 giây/ảnh (tạo mask 0,20 s, sinh ảnh 1,83 s; trung bình 8 ảnh áo/quần/đầm). Bộ nhớ: 3,4 GB cấp phát, 4,3 GB dự trữ."),
  B("API (FastAPI): POST /tryon gồm ảnh người, ảnh sản phẩm, loại đồ, và hai trường tuỳ chọn loại con, độ dài; giá trị sai trả lỗi 400."),

  H1("7. Khó khăn và cách xử lý"),
  B("Hai lần tinh chỉnh đầu không sửa được lỗi đổi dáng: rà soát lại mã và kiểm tra thực nghiệm để tách lỗi cài đặt khỏi giới hạn phương pháp (mục 4.3), rồi chuyển sang cải thiện không cần huấn luyện (mục 4.4) và giảm “quên” (mục 5.1)."),
  B("GPU laptop bị khoá xung nhịp (giới hạn công suất) làm số đo thời gian sai; đã khắc phục và đo lại. Số 2,08 giây/ảnh là sau khi khắc phục."),
  B("Chi phí GPU: tinh chỉnh lần 2 kèm thí nghiệm đối chứng khoảng 5 USD; lần 3 khoảng 3 USD. Các bước dữ liệu, đánh giá DressCode và chấm mù chạy trên máy cá nhân."),

  H1("8. Kế hoạch Tuần 5–6 (đến 08/11/2026)"),
  B("Tìm kiếm thời trang: tinh chỉnh SigLIP2 trên dữ liệu sản phẩm đã thu thập, xây dựng bộ truy vấn tiếng Việt và đánh giá Recall@K."),
  B("Bàn giao API thử đồ cho bạn Vinh; chốt cấu trúc dữ liệu sản phẩm (cần thêm loại con và độ dài đồ cho API)."),
  B("Báo cáo quyển: phần Phương pháp và Thực nghiệm của chức năng Thử đồ ảo (dùng kết quả mục 4–5)."),
  B("Chuẩn bị bộ ảnh demo cho mỗi loại đồ (ghi rõ là ảnh chọn lọc). Nếu còn thời gian: phân tích riêng các ca lỗi đầm."),

  H1("9. Tài liệu đính kèm"),
  B("Mã nguồn: services/tryon/ (dịch vụ, cổng kiểm tra tự động), scripts/train/ (tinh chỉnh, trộn trọng số, kiểm tra forward), scripts/data/ (dữ liệu, dựng bộ chấm mù cuối)."),
  B("Kết quả: runs/ (nhật ký huấn luyện ft2, ft3), results/dc_local/ (DressCode), results/gate_ft2/, results/gate_ft3/ (cổng tự động), results/final_blind/ (bộ chấm mù cuối, khoá A/B, phiếu chấm của 3 người)."),

  H1("10. Tài liệu tham khảo chính"),
  B("“Rethinking Garment Conditioning in Diffusion-based Virtual Try-On: Decouple, Don't Denoise” (DeCo-VTON), ECCV 2026, arXiv:2511.18775."),
  B("M. Wortsman et al., “Robust fine-tuning of zero-shot models” (WiSE-FT), CVPR 2022, arXiv:2109.01903."),
  B("J. Zhou et al., “DREAM: Diffusion Rectification and Estimation-Adaptive Models”, CVPR 2024, arXiv:2312.00210."),
  B("D. Morelli et al., “Dress Code: High-Resolution Multi-Category Virtual Try-On”, ECCV 2022, arXiv:2204.08532."),
  B("CrossVTON, arXiv:2502.14373; BooW-VTON, CVPR 2025 — hướng dữ liệu cặp chéo loại / không cần mask."),
  B("Tstars-Tryon 1.0 (bộ đánh giá Tstars-VTON), arXiv:2604.19748."),
];

const doc = new Document({
  creator: "Nguyễn Xuân Hải", lastModifiedBy: "Nguyễn Xuân Hải", title: "Báo cáo tiến độ Tuần 4",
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
