"""Xuất bảng đo tốc độ / VRAM / chất lượng (RTX 4060 8 GB) ra Excel: results/bench_local/BANG_DO_TOC_DO_VRAM.xlsx
Nguồn số: ~/vton_bench/res/e2e_summary.json (DressCode), res/wild/*/log.jsonl + vram.json (ảnh đời thường),
res/smoke/fashn_* (FASHN chạy thử). Chạy: ~/vton_bench/.venv_crawl/bin/python scripts/bench/make_bench_xlsx.py
"""
import glob, json, os

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.formatting.rule import FormulaRule
from openpyxl.utils import get_column_letter

B = os.path.expanduser("~/vton_bench/res")
OUT = "results/bench_local/BANG_DO_TOC_DO_VRAM.xlsx"
F = "Arial"
H = Font(name=F, bold=True, color="FFFFFF"); HF = PatternFill("solid", fgColor="2B4A6F")
N = Font(name=F); BOLD = Font(name=F, bold=True); BLUE = Font(name=F, color="0000FF")
TH = Side(style="thin", color="C8C8C8"); BOX = Border(left=TH, right=TH, top=TH, bottom=TH)
GOOD = PatternFill("solid", fgColor="E3F2E8"); BAD = PatternFill("solid", fgColor="F8E3E1"); NOTE = PatternFill("solid", fgColor="FFF6D5")
NAME = {"catvton": "CatVTON", "deco": "DeCo-VTON", "fastfit": "FastFit", "mobile": "Mobile-VTON", "fashn": "FASHN v1.5"}
CAT = {"upper": "Áo", "lower": "Quần / chân váy", "dress": "Đầm"}
MASKER_GB = 1.32  # VRAM bộ tạo mask (CatVTON 512 alloc 3,92 − UNet 2,60) — DeCo dùng chung bộ tạo mask này


def header(ws, row, cols, widths=None):
    for j, c in enumerate(cols, 1):
        x = ws.cell(row=row, column=j, value=c); x.font = H; x.fill = HF; x.border = BOX
        x.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    ws.row_dimensions[row].height = 45
    for j, w in enumerate(widths or [], 1):
        ws.column_dimensions[get_column_letter(j)].width = w


def put(ws, r, c, v, fmt=None, font=N):
    x = ws.cell(row=r, column=c, value=v); x.font = font; x.border = BOX
    if fmt: x.number_format = fmt
    return x


def split(cfg):  # "deco_512_s10" → (model, độ phân giải, số bước)
    m, res, s = cfg.split("_"); return NAME[m], ("512 × 384" if res == "512" else "1024 × 768" if res == "1024" else "576 × 864"), int(s[1:])


wb = Workbook()
# ---------- Sheet 1: giải thích ----------
g = wb.active; g.title = "Giai thich"
lines = [
    ("BẢNG ĐO MODEL THỬ ĐỒ TRÊN MÁY TRIỂN KHAI (RTX 4060 Laptop, 8 GB VRAM) — đo 12–13/10/2026", BOLD),
    ("", N),
    ("Các khái niệm", BOLD),
    ("Số bước (bước khử nhiễu): model sinh ảnh bắt đầu từ ảnh nhiễu ngẫu nhiên rồi 'gọt' dần thành ảnh thật qua nhiều lần chạy "
     "model liên tiếp. Mỗi lần chạy là 1 bước. Nhiều bước → ảnh thường đẹp/chi tiết hơn nhưng chờ lâu hơn (thời gian sinh ảnh tăng "
     "gần tỉ lệ thuận với số bước). Ví dụ: 10 bước ≈ một nửa thời gian của 20 bước.", N),
    ("Độ phân giải: kích thước ảnh model tạo ra (rộng × cao). 1024×768 có số điểm ảnh gấp 4 lần 512×384 nên chậm hơn ~4–5 lần.", N),
    ("Tạo mask (tiền xử lý): bước tìm vùng món đồ trên ảnh người (áo/quần/váy) trước khi thay đồ. Mobile-VTON không cần bước này.", N),
    ("Sinh ảnh: thời gian model vẽ ra ảnh người mặc món đồ mới.", N),
    ("Tổng thời gian = Tạo mask + Sinh ảnh = thời gian người dùng phải chờ cho 1 ảnh (model đã nạp sẵn).", N),
    ("VRAM dùng (alloc): bộ nhớ GPU model thực sự dùng lúc cao nhất. VRAM giữ (reserved): bộ nhớ PyTorch chiếm thật trên GPU "
     "(gồm phần dự phòng) — con số này phải < 8 GB.", N),
    ("LPIPS (càng THẤP càng tốt): độ khác biệt cảm nhận giữa ảnh model tạo ra và ảnh thật (ảnh đáp án). 0 = giống hệt. "
     "Tính trên ảnh DressCode có đáp án; mọi ảnh thu về 512×384 để so công bằng giữa 2 độ phân giải.", N),
    ("SSIM (càng CAO càng tốt): độ giống nhau về cấu trúc với ảnh thật, tối đa 1.", N),
    ("", N),
    ("Cách đọc nhanh", BOLD),
    ("Sheet 'Tong hop': mỗi dòng là 1 cấu hình (model + độ phân giải + số bước), sắp từ nhanh đến chậm. Ô xanh = đạt mục tiêu "
     "(≤ 5 giây; vừa 8 GB); ô đỏ = không đạt. Ngưỡng nằm ở ô vàng đầu sheet, sửa được.", N),
    ("Sheet 'Theo loai do': số chi tiết riêng cho áo / quần-chân váy / đầm.", N),
    ("Sheet 'Anh doi thuong': tốc độ trên 150 ảnh chụp đời thường (chất lượng chờ chấm mù).", N),
    ("Sheet 'Da loai': model không đạt (quá chậm hoặc không vừa 8 GB).", N),
    ("", N),
    ("Điều kiện đo: model nạp sẵn, mỗi lần 1 ảnh, bf16, chạy khởi động 1 lần trước khi đo; trung bình 20 ảnh/loại đồ. "
     "Script: scripts/bench/ và ~/vton_bench/e2e_*.py.", N),
]
g.column_dimensions["A"].width = 130
for i, (t, f) in enumerate(lines, 1):
    c = g.cell(row=i, column=1, value=t); c.font = f; c.alignment = Alignment(wrap_text=True, vertical="top")

# ---------- Sheet 2: tổng hợp DressCode ----------
rows = json.load(open(f"{B}/e2e_summary.json"))
ws = wb.create_sheet("Tong hop")
ws["A1"] = "Ngưỡng thời gian chờ (giây)"; ws["A1"].font = BOLD; ws["C1"] = 5; ws["C1"].font = BLUE; ws["C1"].fill = NOTE
ws["A2"] = "VRAM tối đa của máy (GB)"; ws["A2"].font = BOLD; ws["C2"] = 8; ws["C2"].font = BLUE; ws["C2"].fill = NOTE
ws["A3"] = "VRAM bộ tạo mask cộng cho DeCo-VTON (GB)"; ws["A3"].font = BOLD; ws["C3"] = MASKER_GB; ws["C3"].font = BLUE; ws["C3"].fill = NOTE
ws["C3"].comment = Comment("= CatVTON 512 VRAM dùng 3,92 GB − phần UNet 2,60 GB. DeCo-VTON dùng chung bộ tạo mask của CatVTON "
                           "nên khi đo riêng DeCo chưa tính phần này.", "Nguyễn Xuân Hải")
cols = ["Model", "Độ phân giải", "Số bước", "Loại đồ có", "Tạo mask (s)", "Sinh ảnh (s)", "Tổng (s)", "VRAM dùng (GB)",
        "VRAM giữ (GB)", "LPIPS áo ↓", "LPIPS quần ↓", "LPIPS đầm ↓", "LPIPS TB ↓", "Đạt thời gian?", "Vừa VRAM?"]
header(ws, 5, cols, [14, 13, 9, 14, 11, 11, 10, 11, 11, 11, 11, 11, 11, 12, 11])
by = {}
for r in rows:
    by.setdefault(r["cfg"], {})[r["cat"]] = r
order = sorted(by, key=lambda k: sum(v["total"] for v in by[k].values()) / len(by[k]))
for i, cfg in enumerate(order, 6):
    d = by[cfg]; m, res, st = split(cfg); first = next(iter(d.values()))
    avg = lambda k: sum(v[k] for v in d.values()) / len(d)
    put(ws, i, 1, m, font=BOLD); put(ws, i, 2, res); put(ws, i, 3, st)
    put(ws, i, 4, "chỉ áo" if len(d) == 1 else "áo, quần, đầm")
    put(ws, i, 5, round(avg("pre"), 2), "0.00"); put(ws, i, 6, round(avg("gen"), 2), "0.00")
    put(ws, i, 7, f"=E{i}+F{i}", "0.00", BOLD)
    alloc = first["alloc"]
    put(ws, i, 8, f"={alloc:.2f}+$C$3" if m == "DeCo-VTON" else round(alloc, 2), "0.00")
    put(ws, i, 9, round(first["reserved"], 2), "0.00")
    for j, c in enumerate(["upper", "lower", "dress"], 10):
        put(ws, i, j, round(d[c]["lpips384"], 4) if c in d else "–", "0.000")
    put(ws, i, 13, f'=IFERROR(AVERAGE(J{i}:L{i}),"–")', "0.000")
    put(ws, i, 14, f'=IF(G{i}<=$C$1,"Đạt","Không")'); put(ws, i, 15, f'=IF(MAX(H{i},I{i})<$C$2,"Vừa","Không")')
last = 5 + len(order)
for col in ["N", "O"]:
    rng = f"{col}6:{col}{last}"
    ws.conditional_formatting.add(rng, FormulaRule(formula=[f'OR({col}6="Đạt",{col}6="Vừa")'], fill=GOOD))
    ws.conditional_formatting.add(rng, FormulaRule(formula=[f'{col}6="Không"'], fill=BAD))
ws.cell(row=last + 2, column=1, value="Nguồn: đo trên RTX 4060 Laptop 8 GB, ảnh DressCode test (paired), 20 cặp/loại đồ. "
        "LPIPS tính ở 512×384. Mobile-VTON chỉ có áo nên LPIPS TB = LPIPS áo.").font = Font(name=F, italic=True)
ws.freeze_panes = "B6"

# ---------- Sheet 3: theo loại đồ ----------
w3 = wb.create_sheet("Theo loai do")
header(w3, 1, ["Model", "Độ phân giải", "Số bước", "Loại đồ", "Tạo mask (s)", "Sinh ảnh (s)", "Tổng (s)", "SSIM ↑ (512)",
               "LPIPS ↓ (512)", "SSIM ↑ (gốc)", "LPIPS ↓ (gốc)", "Số ảnh"], [14, 13, 9, 16, 11, 11, 10, 11, 11, 11, 11, 8])
i = 2
for c in ["upper", "lower", "dress"]:
    for r in sorted([r for r in rows if r["cat"] == c], key=lambda r: r["total"]):
        m, res, st = split(r["cfg"])
        vals = [m, res, st, CAT[c], round(r["pre"], 2), round(r["gen"], 2), f"=E{i}+F{i}", round(r["ssim384"], 4),
                round(r["lpips384"], 4), round(r["ssim"], 4), round(r["lpips"], 4), r["n"]]
        fm = [None, None, None, None, "0.00", "0.00", "0.00", "0.000", "0.000", "0.000", "0.000", "0"]
        for j, (v, f_) in enumerate(zip(vals, fm), 1):
            put(w3, i, j, v, f_, BOLD if j in (1, 7) else N)
        i += 1
w3.freeze_panes = "B2"

# ---------- Sheet 4: ảnh đời thường ----------
w4 = wb.create_sheet("Anh doi thuong")
header(w4, 1, ["Model", "Độ phân giải", "Số bước", "Ảnh chạy được", "Tạo mask (s)", "Sinh ảnh (s)", "Tổng (s)",
               "VRAM dùng (GB)", "VRAM giữ (GB)"], [14, 13, 9, 13, 11, 11, 10, 11, 11])
cat_pre = None
wild = sorted(glob.glob(f"{B}/wild/*_s*"))
for d in wild:
    if os.path.basename(d).startswith("catvton"):
        L = [json.loads(l) for l in open(f"{d}/log.jsonl") if "error" not in l]
        cat_pre = round(sum(x["pre"] for x in L) / len(L), 2)
i = 2
for d in wild:
    cfg = os.path.basename(d); m, res, st = split(cfg)
    L = [json.loads(l) for l in open(f"{d}/log.jsonl")]; ok = [x for x in L if "error" not in x]
    v = json.load(open(f"{d}/vram.json"))
    pre = [x["pre"] for x in ok if x.get("pre") is not None]
    pre_v = round(sum(pre) / len(pre), 2) if pre else cat_pre
    vals = [m, res, st, f"{len(ok)}/{len(L)}", pre_v, round(sum(x["gen"] for x in ok) / len(ok), 2), f"=E{i}+F{i}",
            (f"={v['peak_alloc_gb']:.2f}+'Tong hop'!$C$3" if m == "DeCo-VTON" else round(v["peak_alloc_gb"], 2)),
            round(v["peak_reserved_gb"], 2)]
    for j, (val, f_) in enumerate(zip(vals, [None, None, None, None, "0.00", "0.00", "0.00", "0.00", "0.00"]), 1):
        put(w4, i, j, val, f_, BOLD if j in (1, 7) else N)
    if m == "DeCo-VTON":
        w4.cell(row=i, column=5).comment = Comment("Dùng mask của bộ tạo mask CatVTON → lấy thời gian tạo mask của CatVTON.", "Nguyễn Xuân Hải")
    i += 1
w4.cell(row=i + 1, column=1, value="150 ảnh Tstars + VTONQA (50 áo / 50 quần-chân váy / 50 đầm; Mobile-VTON chỉ 50 áo). "
        "Chất lượng: chờ chấm mù.").font = Font(name=F, italic=True)

# ---------- Sheet 5: đã loại ----------
w5 = wb.create_sheet("Da loai")
header(w5, 1, ["Model", "Cấu hình", "Tổng (s)", "VRAM dùng (GB)", "VRAM giữ (GB)", "Lý do loại"], [24, 22, 10, 12, 12, 60])
i = 2
for d in sorted(glob.glob(f"{B}/smoke/fashn_*"), key=lambda p: int(p.split("_s")[-1])):
    L = [json.loads(l) for l in open(f"{d}/log.jsonl")]; v = json.load(open(f"{d}/vram.json"))
    st = int(d.split("_s")[-1])
    for j, (val, f_) in enumerate(zip(["FASHN v1.5", f"576 × 864, {st} bước", round(sum(x["total"] for x in L) / len(L), 2),
                                       round(v["peak_alloc_gb"], 2), round(v["peak_reserved_gb"], 2), "Quá chậm (đo thật, 4 mẫu)"],
                                      [None, None, "0.00", "0.00", "0.00", None]), 1):
        put(w5, i, j, val, f_)
    i += 1
for name, cfg, why in [("IDM-VTON", "1024 × 768, 30 bước", "Cần 16,4 GB VRAM — không chạy được trên 8 GB (trên H100: 4,46 s/ảnh)"),
                       ("FLUX.2-klein-9B", "1024, 4 bước", "~20 GB VRAM — không vừa 8 GB"),
                       ("FireRed-Image-Edit-1.1", "–", "~30 GB VRAM — không vừa 8 GB"),
                       ("JCo-MVTON / RefTon / FitVTON", "nền FLUX 12B", "Vài chục GB VRAM — không vừa 8 GB"),
                       ("Qwen-Image-Edit-2511", "20B", "≥ 40 GB VRAM — không vừa 8 GB")]:
    for j, val in enumerate([name, cfg, "–", "–", "–", why], 1):
        put(w5, i, j, val)
    i += 1

os.makedirs(os.path.dirname(OUT), exist_ok=True)
wb.save(OUT)
print("đã lưu", OUT)
