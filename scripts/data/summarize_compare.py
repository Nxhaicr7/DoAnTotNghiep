"""Gộp mọi chỉ số của thí nghiệm so sánh 3 model vào MỘT bảng, khỏi phải mở từng file json/csv.

Đọc results/compare/dc/metrics_*.json, *_per_image.csv, fid_*.json và results/compare/wild/<model>/log.jsonl,
ghi ra results/compare/TONG_HOP.md (bảng dễ đọc) và results/compare/tong_hop.csv (mở bằng Excel).

    python3 scripts/data/summarize_compare.py
"""
import csv
import json
import os
import statistics

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results", "compare"))
MODELS = {"idm": "IDM-VTON", "catvton": "CatVTON-mix", "fastfit": "FastFit-SR"}
CATS = {"upper_body": "Áo", "lower_body": "Quần/chân váy", "dresses": "Đầm"}


def jload(path):
    return json.load(open(path)) if os.path.exists(path) else None


def per_image(m, c):
    return {r["image"]: float(r["lpips"]) for r in csv.DictReader(open(f"{ROOT}/dc/metrics_{m}_{c}_per_image.csv"))}


def main():
    rows, md = [], []
    md.append("# Tổng hợp chỉ số — so sánh 3 model\n")
    md.append("_Tự sinh bởi `scripts/data/summarize_compare.py`. ↑ = càng cao càng tốt, ↓ = càng thấp càng tốt. "
              "**In đậm** = tốt nhất trong cột. Chỉ số chính: LPIPS. KID bỏ (âm do ít ảnh)._\n")

    # A. DressCode: SSIM / LPIPS / FID theo loại
    data = {}
    for m in MODELS:
        for c in list(CATS) + ["all"]:
            met = jload(f"{ROOT}/dc/metrics_{m}_{c}.json") or {}
            fid = jload(f"{ROOT}/dc/fid_{m}_{c}.json") or {}
            data[(m, c)] = {"ssim": met.get("ssim_mean"), "lpips": met.get("lpips_mean"), "fid": fid.get("fid"),
                            "n": met.get("n_images") or fid.get("n_images")}
    md.append("## A. DressCode (có ảnh đáp án, 100 cặp/loại, 1024×768)\n")
    head = "| Model | " + " | ".join(f"{v} SSIM↑ | {v} LPIPS↓ | {v} FID↓" for v in CATS.values()) + " | FID↓ cả 300 ảnh |"
    md.append(head)
    md.append("|" + "---|" * (2 + 3 * len(CATS)))
    best = {}
    for c in list(CATS) + ["all"]:
        for k, better in (("ssim", max), ("lpips", min), ("fid", min)):
            vals = [data[(m, c)][k] for m in MODELS if data[(m, c)][k] is not None]
            best[(c, k)] = better(vals) if vals else None
    fmt = lambda v, c, k, d: ("—" if v is None else (f"**{v:.{d}f}**" if v == best[(c, k)] else f"{v:.{d}f}"))
    for m, name in MODELS.items():
        cells = []
        for c in CATS:
            d = data[(m, c)]
            cells += [fmt(d["ssim"], c, "ssim", 4), fmt(d["lpips"], c, "lpips", 4), fmt(d["fid"], c, "fid", 2)]
            rows.append({"phan": "A_dresscode", "model": name, "loai": CATS[c], "ssim": d["ssim"],
                         "lpips": d["lpips"], "fid": d["fid"], "n": d["n"]})
        cells.append(fmt(data[(m, "all")]["fid"], "all", "fid", 2))
        rows.append({"phan": "A_dresscode", "model": name, "loai": "Cả 3 loại", "fid": data[(m, "all")]["fid"],
                     "n": data[(m, "all")]["n"]})
        md.append(f"| {name} | " + " | ".join(cells) + " |")

    # Tỉ lệ thắng theo từng ảnh (LPIPS thấp hơn)
    md.append("\n### Tỉ lệ ảnh thắng theo LPIPS (so từng cặp ảnh cùng đầu vào)\n")
    md.append("| So sánh | " + " | ".join(CATS.values()) + " |")
    md.append("|---|" + "---|" * len(CATS))
    keys = list(MODELS)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            cells = []
            for c in CATS:
                pa, pb = per_image(a, c), per_image(b, c)
                common = pa.keys() & pb.keys()
                win = sum(pa[k] < pb[k] for k in common)
                cells.append(f"{100 * win / len(common):.0f}%")
                rows.append({"phan": "A_win_rate", "model": f"{MODELS[a]} tốt hơn {MODELS[b]}", "loai": CATS[c],
                             "win_rate_pct": round(100 * win / len(common), 1), "n": len(common)})
            md.append(f"| {MODELS[a]} tốt hơn {MODELS[b]} | " + " | ".join(cells) + " |")

    # B. Ảnh đời thường: số ảnh OK / lỗi / thời gian
    md.append("\n## B. Ảnh đời thường (không có đáp án → chất lượng xem phần chấm mù)\n")
    md.append("| Model | Ảnh sinh được | Lỗi tiền xử lý | Giây/ảnh (trung vị, chạy SONG SONG 3 model — không phải tốc độ thật) |")
    md.append("|---|---|---|---|")
    for m, name in MODELS.items():
        path = f"{ROOT}/wild/{m}/log.jsonl"
        if not os.path.exists(path):
            continue
        log = [json.loads(l) for l in open(path)]
        ok = [x["sec"] for x in log if "error" not in x]
        md.append(f"| {name} | {len(ok)}/{len(log)} | {len(log) - len(ok)} | {statistics.median(ok):.1f} |")
        rows.append({"phan": "B_wild", "model": name, "ok": len(ok), "total": len(log),
                     "sec_median_parallel": round(statistics.median(ok), 1)})

    blind = f"{ROOT}/blind/ratings.csv"
    md.append("\n## B. Chấm mù\n")
    md.append("Chưa có. Chấm xong: `python3 scripts/data/make_blind_sheet.py --score results/compare/blind/ratings.csv "
              "--out results/compare/blind`." if not os.path.exists(blind) else
              "Có `blind/ratings.csv` → chạy lệnh `--score` ở trên để in bảng điểm.")

    with open(f"{ROOT}/TONG_HOP.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    fields = ["phan", "model", "loai", "ssim", "lpips", "fid", "n", "win_rate_pct", "ok", "total", "sec_median_parallel"]
    with open(f"{ROOT}/tong_hop.csv", "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: Excel đọc đúng tiếng Việt
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(open(f"{ROOT}/TONG_HOP.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
