"""Kiểm định thống kê cho mục 3.3.5 (tìm kiếm), chỉ đọc file kết quả đã lưu, không cần GPU.

a) Bộ tiếng Việt 2.476 sp: McNemar chính xác trên R@10 từng truy vấn (file *_ranks.json do siglip_vn_eval.py ghi).
b) 121 truy vấn gán nhãn tay: McNemar trên Success@10; Wilcoxon + bootstrap 95% cho chênh lệch NDCG@10.

Chạy từ gốc repo:  python3 scripts/siglip_mcnemar.py
"""
import json
import math
import random

A = "KET_QUA_BAO_CAO/3.3_tim_kiem/bang_3.6_tieng_viet"
B = "KET_QUA_BAO_CAO/3.3_tim_kiem/bang_3.7_gan_nhan_tay"


def mcnemar_exact(b, c):
    """p hai phía của McNemar chính xác: b, c = số cặp bất đồng (chỉ A đúng, chỉ B đúng)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(hit_a, hit_b):
    b = sum(x and not y for x, y in zip(hit_a, hit_b))
    c = sum(y and not x for x, y in zip(hit_a, hit_b))
    return b, c, mcnemar_exact(b, c)


def fmt(p):
    return "< 0,0001" if p < 1e-4 else f"{p:.4f}".replace(".", ",")


# ---- a) bộ tiếng Việt, R@10 ----
flat = {}
for line in open("results/siglip_vn/eval_vn.jsonl"):
    r = json.loads(line)
    flat[r["id"]] = r["img_type"] == "flat"

ranks = {name: json.load(open(path)) for name, path in [
    ("gốc", f"{A}/siglip2-so400m-patch14-384_ranks.json"),
    ("chỉ VN", f"{A}/ft/so400m_vn_ranks.json"),
    ("song ngữ", f"{A}/ft/so400m_all_ranks.json"),
]}
ids = ranks["gốc"]["ids"]
assert all(r["ids"] == ids for r in ranks.values())
keep_flat = [flat[i] for i in ids]

print("a) McNemar trên R@10, bộ tiếng Việt (b = chỉ mô hình 1 đúng, c = chỉ song ngữ đúng)")
for typ in ("q_short", "q_short_flat", "q_long"):
    key = typ.replace("_flat", "")
    hits = {}
    for name, r in ranks.items():
        h = [x < 10 for x in r[key]]
        hits[name] = [x for x, f in zip(h, keep_flat) if f] if typ.endswith("_flat") else h
    n = len(hits["gốc"])
    r10 = " / ".join(f"{name} {100 * sum(h) / n:.1f}" for name, h in hits.items())
    print(f"  {typ} (n={n}) R@10: {r10}")
    for other in ("gốc", "chỉ VN"):
        b, c, p = compare(hits[other], hits["song ngữ"])
        print(f"    {other:8s} vs song ngữ: b={b}, c={c}, p {fmt(p)}")

# ---- b) 121 truy vấn gán nhãn tay ----
runs = json.load(open(f"{B}/runs.json"))["runs"]
labels = json.load(open(f"{B}/labels.json"))
qs = sorted(runs["goc"])


def ndcg(q, m):
    lab = [labels[q].get(p, 0) for p in runs[m][q]]
    ideal = sorted(labels[q].values(), reverse=True)[:10]
    dcg = sum(x / math.log2(i + 2) for i, x in enumerate(lab))
    idcg = sum(x / math.log2(i + 2) for i, x in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


s10 = {m: [any(labels[q].get(p, 0) == 2 for p in runs[m][q][:10]) for q in qs] for m in ("goc", "train")}
b, c, p = compare(s10["goc"], s10["train"])
print(f"\nb) 121 truy vấn: Success@10 gốc {100 * sum(s10['goc']) / len(qs):.1f} / song ngữ "
      f"{100 * sum(s10['train']) / len(qs):.1f}; McNemar b={b}, c={c}, p {fmt(p)}")

d = [ndcg(q, "train") - ndcg(q, "goc") for q in qs]
print(f"   NDCG@10 tăng {100 * sum(d) / len(d):.1f} điểm")

# Wilcoxon dấu-hạng, xấp xỉ chuẩn có hiệu chỉnh hạng bằng nhau (bỏ chênh lệch 0, như scipy zero_method='wilcox')
nz = [x for x in d if abs(x) > 1e-12]
order = sorted(range(len(nz)), key=lambda i: abs(nz[i]))
rank = [0.0] * len(nz)
i = 0
ties = 0.0
while i < len(order):
    j = i
    while j + 1 < len(order) and abs(abs(nz[order[j + 1]]) - abs(nz[order[i]])) < 1e-12:
        j += 1
    for k in range(i, j + 1):
        rank[order[k]] = (i + j) / 2 + 1
    t = j - i + 1
    ties += t ** 3 - t
    i = j + 1
n = len(nz)
w_plus = sum(r for r, x in zip(rank, nz) if x > 0)
mu = n * (n + 1) / 4
sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - ties / 48)
z = (w_plus - mu) / sd
p_w = math.erfc(abs(z) / math.sqrt(2))
print(f"   Wilcoxon: n khác 0 = {n}, W+ = {w_plus:.1f}, z = {z:.2f}, p {fmt(p_w)}")

rng = random.Random(0)
boot = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(10000))
print(f"   Bootstrap 95% (10.000 lần, seed 0): [{100 * boot[249]:.1f}; {100 * boot[9749]:.1f}]")
