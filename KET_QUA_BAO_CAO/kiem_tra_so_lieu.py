"""Tính lại các số trong báo cáo mà repo KHÔNG có script tính điểm riêng (chỉ đọc file kết quả, không chạy model).

  - Bảng 3.2: tỉ lệ "dùng được" theo ĐA SỐ 3 người chấm (make_blind_v2.py --score chỉ in tỉ lệ gộp mọi lượt chấm, không theo đa số).
  - Bảng 3.3: số cặp ảnh train theo giới tính / loại đồ (5.919 cặp).
  - Bảng 3.7: Success@1/5/10, P@10, P@10 (nhãn ≥ 1), NDCG@10 trên 121 truy vấn gán nhãn tay.

Chạy ở thư mục gốc repo:  python3 KET_QUA_BAO_CAO/kiem_tra_so_lieu.py   (chỉ đọc bản sao trong KET_QUA_BAO_CAO/)
Các bảng khác đã có script riêng, xem README.md cùng thư mục.
"""
import collections, csv, glob, json, math

# ---- Bảng 3.2: chấm mù v2, 150 ảnh đời thường, 4 mô hình ----
key = json.load(open("KET_QUA_BAO_CAO/3.2_thu_do/bang_3.2_chon_mo_hinh/key.json"))
cat = {json.loads(l)["id"]: json.loads(l)["category"] for l in open("KET_QUA_BAO_CAO/3.2_thu_do/bang_3.2_chon_mo_hinh/wild.jsonl")}
votes = collections.defaultdict(list)
for fn in glob.glob("KET_QUA_BAO_CAO/3.2_thu_do/bang_3.2_chon_mo_hinh/ratings/*.csv"):
    for r in csv.DictReader(open(fn)):
        votes[(r["id"], r["label"])].append(int(r["usable"]))
t = collections.defaultdict(lambda: [0, 0])
for (i, lab), u in votes.items():
    ok = sum(u) * 2 > len(u)  # quá nửa số người chấm
    for c in ("all", cat[i]):
        t[(key[i][lab], c)][0] += ok
        t[(key[i][lab], c)][1] += 1
print("Bảng 3.2 — tỉ lệ dùng được theo đa số (Tất cả / Áo / Quần-chân váy / Đầm)")
for m in ("deco", "fastfit", "catvton", "mobile"):
    print(f"  {m:8s}", " / ".join(f"{100 * t[(m, c)][0] / t[(m, c)][1]:.0f}%" if t[(m, c)][1] else "–"
                                for c in ("all", "upper", "lower", "dress")))

# ---- Bảng 3.3: phân bố dữ liệu train thử đồ (ft2/ft3) ----
# Ảnh shop VN không ghi giới tính ("?") xếp theo shop, đúng luật trong scripts/train/select_balanced.py (WOMEN_SHOPS):
# Dottie, NEM, Marc, Chicland = đồ nữ; Aristino, Biluxury, Torano = đồ nam.
NU = {"dottie.vn", "nemshop.vn", "marcfashion.vn", "chicland.vn"}
rows = [json.loads(l) for l in open("KET_QUA_BAO_CAO/3.2_thu_do/bang_3.3_du_lieu_train/index_train.jsonl")]
g = lambda r: r["gender"] if r["gender"] != "?" else ("F" if r["source"] in NU else "M")
c = collections.Counter((g(r), r["cat"], r.get("sub") if r["cat"] == "lower" else None) for r in rows)
print(f"\nBảng 3.3 — {len(rows)} cặp")
for (gd, ct, sub), n in sorted(c.items(), key=str):
    print(f"  {'Nam' if gd == 'M' else 'Nữ'} – {ct}{' / ' + sub if sub else ''}: {n}")

# ---- Bảng 3.7: 121 truy vấn gán nhãn tay ----
D = "KET_QUA_BAO_CAO/3.3_tim_kiem/bang_3.7_gan_nhan_tay"
runs = json.load(open(f"{D}/runs.json"))["runs"]
labels = json.load(open(f"{D}/labels.json"))
print("\nBảng 3.7 — Success@1 / @5 / @10 / P@10 / P@10(≥1) / NDCG@10 (%)")
for m in ("goc", "train"):
    s = collections.defaultdict(float)
    qs = sorted(runs[m])
    for q in qs:
        lab = [labels[q].get(p, 0) for p in runs[m][q]]
        for k in (1, 5, 10):
            s[f"S@{k}"] += any(x == 2 for x in lab[:k])
        s["P@10"] += sum(x == 2 for x in lab) / 10
        s["P@10>=1"] += sum(x >= 1 for x in lab) / 10
        ideal = sorted(labels[q].values(), reverse=True)[:10]  # ideal = sắp xếp nhãn của cả pool đã chấm
        dcg = sum(x / math.log2(i + 2) for i, x in enumerate(lab))  # lợi ích tuyến tính 0/1/2
        idcg = sum(x / math.log2(i + 2) for i, x in enumerate(ideal))
        s["NDCG@10"] += dcg / idcg if idcg else 0
    print(f"  {m:6s} (n={len(qs)})", " / ".join(f"{100 * s[k] / len(qs):.1f}" for k in ("S@1", "S@5", "S@10", "P@10", "P@10>=1", "NDCG@10")))
