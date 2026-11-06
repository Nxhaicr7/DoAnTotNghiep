"""Tạo trang CHẤM MÙ cho phần ảnh đời thường của thí nghiệm so sánh (mục 5.3 báo cáo Tuần 1).

Mỗi mẫu: ảnh người + ảnh đồ + 3 kết quả xếp NGẪU NHIÊN, gắn nhãn A/B/C (không hiện tên model). Chấm theo 3 tiêu chí
của mục 5.3: (1) món đồ giữ đúng 1–5, (2) người & khuôn mặt giữ nguyên 1–5, (3) có lỗi hình ảnh rõ không; nếu có lỗi
thì xem mask (nút "Xem mask") để ghi lỗi do TIỀN XỬ LÝ (mask sai) hay do SINH ẢNH. Điểm lưu trong trình duyệt
(localStorage) và xuất CSV. Khoá giải mã A/B/C → model nằm riêng ở key.json (không nhúng vào trang).

    python3 make_blind_sheet.py --results results/compare/wild --data compare_data/wild --out results/compare/blind
    # mở results/compare/blind/index.html bằng trình duyệt; chấm xong bấm "Xuất CSV"
    python3 make_blind_sheet.py --score results/compare/blind/ratings.csv --out results/compare/blind
"""
import argparse
import collections
import csv
import json
import os
import random

from PIL import Image

MODELS = ["idm", "catvton", "fastfit"]
H = 512  # thu nhỏ ảnh cho trang nhẹ


def thumb(src, dst):
    if not os.path.exists(dst):
        im = Image.open(src).convert("RGB")
        im.resize((round(im.width * H / im.height), H), Image.LANCZOS).save(dst, quality=88)


def build(args):
    rng = random.Random(args.seed)
    os.makedirs(os.path.join(args.out, "img"), exist_ok=True)
    samples, key = [], {}
    for line in open(os.path.join(args.data, "wild.jsonl")):
        s = json.loads(line)
        outs = {m: os.path.join(args.results, m, f"{s['id']}.jpg") for m in MODELS}
        if not all(os.path.exists(p) for p in outs.values()):
            continue  # chỉ chấm mẫu cả 3 model đều sinh được (lỗi tiền xử lý đếm riêng từ log.jsonl)
        order = MODELS[:]
        rng.shuffle(order)
        key[s["id"]] = dict(zip("ABC", order))
        item = {"id": s["id"], "category": s["category"], "source": s["source"]}
        thumb(os.path.join(args.data, s["person"]), os.path.join(args.out, "img", f"{s['id']}_person.jpg"))
        thumb(os.path.join(args.data, s["cloth"]), os.path.join(args.out, "img", f"{s['id']}_cloth.jpg"))
        for letter, m in key[s["id"]].items():
            thumb(outs[m], os.path.join(args.out, "img", f"{s['id']}_{letter}.jpg"))
            thumb(os.path.join(args.results, m, "masks", f"{s['id']}.jpg"),
                  os.path.join(args.out, "img", f"{s['id']}_{letter}_mask.jpg"))
        samples.append(item)
    rng.shuffle(samples)  # xáo cả thứ tự mẫu để không chấm theo cụm nguồn/loại
    with open(os.path.join(args.out, "key.json"), "w") as f:
        json.dump(key, f, indent=1)
    page = open(os.path.join(os.path.dirname(__file__), "blind_sheet_template.html"), encoding="utf-8").read()
    with open(os.path.join(args.out, "index.html"), "w", encoding="utf-8") as f:
        f.write(page.replace("__SAMPLES__", json.dumps(samples)))
    print(f"{len(samples)} mẫu → {args.out}/index.html (khoá: key.json)")


def score(args):
    key = json.load(open(os.path.join(args.out, "key.json")))
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(open(args.score, encoding="utf-8")):
        m = key[r["id"]][r["letter"]]
        for group in ("all", r["category"]):
            a = agg[(group, m)]
            for k in ("garment", "person"):
                if r[k]:
                    a[k].append(int(r[k]))
            a["artifact"].append(r["artifact"] == "1")
            a["src_" + (r["error_source"] or "none")].append(1)
    print(f"{'nhóm':8s} {'model':8s} {'n':>4s} {'đồ(1-5)':>8s} {'người(1-5)':>10s} {'%lỗi':>6s}  nguồn lỗi")
    for (group, m), a in sorted(agg.items()):
        n = len(a["artifact"])
        mean = lambda v: sum(v) / len(v) if v else float("nan")
        src = {k[4:]: len(v) for k, v in a.items() if k.startswith("src_") and k != "src_none"}
        print(f"{group:8s} {m:8s} {n:4d} {mean(a['garment']):8.2f} {mean(a['person']):10.2f} "
              f"{100 * mean(a['artifact']):5.0f}%  {src}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results")
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score", help="CSV đã chấm → in bảng tổng hợp theo model")
    args = ap.parse_args()
    score(args) if args.score else build(args)


if __name__ == "__main__":
    main()
