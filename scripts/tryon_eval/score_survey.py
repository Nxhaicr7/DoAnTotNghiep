"""Chấm khảo sát Google Form "Khảo sát chất lượng thử đồ ảo" (15 cặp GỐC vs ft3_a07 lấy từ chấm mù cuối, mục 40).
Vào: CSV tải từ sheet "Khảo sát chất lượng thử đồ ảo (Responses)" (File → Download → CSV) + key.csv của make_survey_form.py.
Ra (<out>/): phan_hoi_an_danh.csv (KHÔNG tên/MSV), bang_theo_cau.csv, tom_tat.md.
Đơn vị suy luận là 15 CẶP ẢNH, không phải ~1.600 phiếu (cùng 15 cặp được chấm lặp lại) → kiểm định chính = Wilcoxon chính xác
trên tỉ lệ chọn ft3 của từng cặp; khoảng tin cậy = bootstrap chéo (lấy lại người chấm VÀ cặp ảnh độc lập với nhau).
Luật loại (không phụ thuộc model nào thắng): dòng thử không MSV; MSV truyền thêm ở cuối lệnh = người biết đáp án (người làm đồ án:
giữ key.csv, đã chấm mù cuối → không mù); nộp trùng MSV → giữ lần đầu; chọn "Ngang nhau" cả 15 câu.
Chạy (gốc repo): python3 scripts/tryon_eval/score_survey.py <responses.csv> results/khao_sat_form/key.csv results/khao_sat_form/ket_qua [MSV ...]
"""
import collections, csv, datetime, itertools, math, os, random, sys

resp, keyf, out = sys.argv[1:4]
KNOWS_KEY = {x.strip().upper() for x in sys.argv[4:]}
CODE = {"A tốt hơn": "A", "B tốt hơn": "B", "Ngang nhau": "T"}
FREQS = ["Thường xuyên", "Thỉnh thoảng", "Hiếm khi"]
key = list(csv.DictReader(open(keyf)))
Q = len(key)
FT3_POS = ["A" if k["A"] == "ft3_a07" else "B" for k in key]
EXPERT = [(int(k["phieu_A"]), int(k["phieu_B"])) if k["A"] == "ft3_a07" else (int(k["phieu_B"]), int(k["phieu_A"])) for k in key]
LOWER = [q for q in range(Q) if key[q]["loai"] != "top"]
TOPS = [q for q in range(Q) if key[q]["loai"] == "top"]

rows, seen = [], set()
for i, r in enumerate(csv.reader(open(resp))):
    if i == 0:
        continue
    msv, ans = r[1].strip().upper(), [CODE[x] for x in r[4:4 + Q]]
    why = ("dòng thử (không MSV)" if not msv else "người biết đáp án" if msv in KNOWS_KEY else "nộp trùng MSV" if msv in seen
           else "Ngang nhau cả 15 câu" if set(ans) == {"T"} else "")
    seen.add(msv)
    m = ["t" if a == "T" else "f" if a == p else "g" for a, p in zip(ans, FT3_POS)]  # f = ft3, g = gốc, t = ngang
    rows.append(dict(rid=f"r{len(rows) + 1:03d}", time=r[0], freq=r[3], ans=ans, m=m, why=why))
clean = [r for r in rows if not r["why"]]


def vn(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def pv(p):
    return "< 0,001" if p < 0.001 else vn(p, 3)


def pct(k, n):
    return f"{vn(100 * k / n, 0)}%" if n else "–"


def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def counts(rs, q):
    c = collections.Counter(r["m"][q] for r in rs)
    return c["f"], c["g"], c["t"]


def shares(rs, items):
    return [f / (f + g) if f + g else 0.5 for f, g, _ in (counts(rs, q) for q in items)]


def sign_test(k, n):  # hai phía, chính xác
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n) if n else 1.0


def wilcoxon(d):  # hai phía, chính xác (liệt kê mọi tổ hợp dấu), bỏ d = 0, hạng trung bình khi trùng
    d = [x for x in d if abs(x) > 1e-12]; n = len(d)
    order = sorted(range(n), key=lambda i: abs(d[i])); rank = [0.0] * n; i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(d[order[j + 1]]) - abs(d[order[i]])) < 1e-12:
            j += 1
        for k in range(i, j + 1):
            rank[order[k]] = (i + j) / 2 + 1
        i = j + 1
    mu = sum(rank) / 2; w = sum(r for r, x in zip(rank, d) if x > 0)
    ext = sum(abs(sum(r for r, b in zip(rank, s) if b) - mu) >= abs(w - mu) - 1e-9 for s in itertools.product((0, 1), repeat=n))
    return ext / 2 ** n


def boot(rs, items, B=4000, seed=0):  # bootstrap chéo: lấy lại người chấm và cặp ảnh độc lập
    rng = random.Random(seed)
    F = [[r["m"][q] == "f" for q in range(Q)] for r in rs]; G = [[r["m"][q] == "g" for q in range(Q)] for r in rs]
    pooled, mean = [], []
    for _ in range(B):
        rr = [rng.randrange(len(rs)) for _ in rs]; qq = [items[rng.randrange(len(items))] for _ in items]
        tf = tg = 0; sh = []
        for q in qq:
            f = sum(F[i][q] for i in rr); g = sum(G[i][q] for i in rr); tf += f; tg += g; sh.append(f / (f + g) if f + g else 0.5)
        pooled.append(tf / (tf + tg)); mean.append(sum(sh) / len(sh))
    ci = lambda v: (sorted(v)[int(0.025 * B)], sorted(v)[int(0.975 * B) - 1])
    return ci(pooled), ci(mean)


def summary(rs, items=range(Q), do_boot=True):
    items = list(items)
    f = sum(counts(rs, q)[0] for q in items); g = sum(counts(rs, q)[1] for q in items); t = sum(counts(rs, q)[2] for q in items)
    sh = shares(rs, items); net = [sum((r["m"][q] == "f") - (r["m"][q] == "g") for q in items) for r in rs]
    up, down = sum(x > 0 for x in net), sum(x < 0 for x in net)
    s = dict(n=len(rs), f=f, g=g, t=t, pooled=f / (f + g), mean=sum(sh) / len(sh), win=sum(x > 0.5 for x in sh),
             lose=sum(x < 0.5 for x in sh), p_item=wilcoxon([x - 0.5 for x in sh]), up=up, down=down, zero=len(net) - up - down,
             p_rater=sign_test(up, up + down))
    if do_boot:
        s["ci_pooled"], s["ci_mean"] = boot(rs, items)
    return s


def fleiss(rs):  # 3 nhãn ft3 / gốc / ngang
    n, P, tot = len(rs), [], collections.Counter()
    for q in range(Q):
        c = collections.Counter(r["m"][q] for r in rs); tot.update(c); P.append((sum(v * v for v in c.values()) - n) / (n * (n - 1)))
    pe = sum((v / (n * Q)) ** 2 for v in tot.values())
    return (sum(P) / Q - pe) / (1 - pe)


def loo_agree(rs, thr=0.6):  # đồng ý với đa số của NHỮNG NGƯỜI CÒN LẠI, chỉ tính câu đa số rõ (≥ 60% phiếu có chọn)
    tot, res = [counts(rs, q) for q in range(Q)], {}
    for r in rs:
        hit = n = 0
        for q in range(Q):
            f, g, _ = tot[q]; a = r["m"][q]
            f -= a == "f"; g -= a == "g"
            if a == "t" or f + g == 0:
                continue
            maj = "f" if f / (f + g) >= thr else "g" if g / (f + g) >= thr else None
            if maj:
                n += 1; hit += a == maj
        res[r["rid"]] = (hit, n)
    return res


def near_pairs(answers, d_max=2):
    return sum(sum(a != b for a, b in zip(x, y)) <= d_max for x, y in itertools.combinations(answers, 2))


def near_list(rs, d_max=2):
    return [(x, y) for x, y in itertools.combinations(rs, 2) if sum(a != b for a, b in zip(x["ans"], y["ans"])) <= d_max]


def line(name, s):
    b = f" [{vn(100 * s['ci_pooled'][0], 0)}–{vn(100 * s['ci_pooled'][1], 0)}]" if "ci_pooled" in s else ""
    bm = f" [{vn(100 * s['ci_mean'][0], 0)}–{vn(100 * s['ci_mean'][1], 0)}]" if "ci_mean" in s else ""
    n = s["f"] + s["g"] + s["t"]
    return (f"| {name} | {s['n']} | {pct(s['f'], n)} / {pct(s['g'], n)} / {pct(s['t'], n)} | {pct(s['f'], s['f'] + s['g'])}{b} "
            f"| {pct(s['mean'], 1)}{bm} | {s['win']}–{s['lose']} | {pv(s['p_item'])} | {s['up']}–{s['down']}–{s['zero']} "
            f"| {pv(s['p_rater'])} |")


os.makedirs(out, exist_ok=True)
with open(f"{out}/phan_hoi_an_danh.csv", "w", newline="") as fo:
    w = csv.writer(fo)
    w.writerow(["rid", "thoi_gian", "mua_online", *[k["cau"] for k in key], "loai_bo"])
    for r in rows:
        w.writerow([r["rid"], r["time"], r["freq"], *r["ans"], r["why"]])

with open(f"{out}/bang_theo_cau.csv", "w", newline="") as fo:
    w = csv.writer(fo)
    w.writerow(["cau", "loai", "ft3_o_vi_tri", "chon_ft3", "chon_goc", "ngang", "ti_le_ft3_trong_phieu_co_chon", "wilson_lo", "wilson_hi",
                "chuyen_gia_dung_duoc_ft3_tren3", "chuyen_gia_dung_duoc_goc_tren3"])
    for q, k in enumerate(key):
        f, g, t = counts(clean, q); lo, hi = wilson(f, f + g)
        w.writerow([k["cau"], k["loai"], FT3_POS[q], f, g, t, round(f / (f + g), 3), round(lo, 3), round(hi, 3), *EXPERT[q]])

S_all, S = summary(rows), summary(clean)
agree = loo_agree(clean)
rate = sorted(((h / n if n else 0.5), rid) for rid, (h, n) in agree.items())
drop = {rid for _, rid in rate[:round(0.1 * len(clean))]}
S_top10 = summary([r for r in clean if r["rid"] not in drop])
pos = {p: (sum(counts(clean, q)[0] for q in range(Q) if FT3_POS[q] == p), sum(sum(counts(clean, q)[:2]) for q in range(Q) if FT3_POS[q] == p))
       for p in "AB"}
rng = random.Random(1)
marg = [[r["ans"][q] for r in clean] for q in range(Q)]
null = [near_pairs([[rng.choice(marg[q]) for q in range(Q)] for _ in clean]) for _ in range(200)]
identical = collections.Counter("".join(r["ans"]) for r in clean)
near = near_list(clean)
secs = lambda r: datetime.datetime.strptime(r["time"], "%d/%m/%Y %H:%M:%S")
near_fast = [(x, y) for x, y in near if abs((secs(x) - secs(y)).total_seconds()) <= 60]
near_days = sum(x["time"][:10] != y["time"][:10] for x, y in near)
near_tie = sum(x["ans"].count("T") >= 6 and y["ans"].count("T") >= 6 for x, y in near)
S_nf = summary([r for r in clean if r["rid"] not in {y["rid"] for _, y in near_fast}], range(Q), False)
n_why = collections.Counter(r["why"] for r in rows if r["why"])

L = ["# Kết quả khảo sát Google Form: GỐC vs ft3_a07 (15 cặp ảnh)", "",
     f"Sinh bởi `scripts/tryon_eval/score_survey.py`. Câu hỏi: \"ảnh nào trông giống người đó đang mặc đúng món đồ hơn\" (A / B / Ngang nhau).",
     "Vị trí A/B của ft3 cố định theo từng câu (đã xáo khi tạo form; ft3 là A ở 6 câu, B ở 9 câu).", "",
     "## 1. Làm sạch", "", f"- Tổng số phiếu: {len(rows)}"]
L += [f"- Loại \"{k}\": {v}" for k, v in n_why.items()]
L += [f"- **Còn lại: {len(clean)} người** (mua online: " + ", ".join(f"{fq} {sum(r['freq'] == fq for r in clean)}" for fq in FREQS) + ")", "",
      "## 2. Theo từng cặp ảnh (sau làm sạch)", "",
      "| Câu | Loại | Chọn ft3 | Chọn GỐC | Ngang nhau | % ft3 trong phiếu có chọn [Wilson 95%] | Chuyên gia \"dùng được\" ft3 / GỐC (/3) |",
      "|---|---|---|---|---|---|---|"]
for q, k in enumerate(key):
    f, g, t = counts(clean, q); lo, hi = wilson(f, f + g)
    L.append(f"| {q + 1} | {k['loai']} | {f} | {g} | {t} ({pct(t, f + g + t)}) | {pct(f, f + g)} [{vn(100 * lo, 0)}–{vn(100 * hi, 0)}] "
             f"| {EXPERT[q][0]} / {EXPERT[q][1]} |")
L += ["", "## 3. Tổng hợp", "",
      "Cột: phân bố ft3 / GỐC / ngang trên mọi phiếu; % ft3 gộp (trong phiếu có chọn) [bootstrap chéo 95%]; trung bình % ft3 của 15 cặp "
      "[bootstrap chéo]; số cặp ft3 thắng–thua; **p Wilcoxon chính xác trên 15 cặp (kiểm định chính)**; số người nghiêng ft3–GỐC–hoà "
      "(tổng ft3 − GỐC của từng người); p dấu theo người.", "",
      "| Tập | Người | ft3 / GỐC / ngang | % ft3 gộp | TB theo cặp | Cặp thắng–thua | p (cặp) | Người ft3–GỐC–hoà | p (người) |",
      "|---|---|---|---|---|---|---|---|---|",
      line("Sau làm sạch (chính)", S), line(f"Toàn bộ {len(rows)} phiếu", S_all),
      line(f"Bỏ thêm {len(drop)} người lệch đa số nhất", S_top10),
      line("Chỉ áo (8 cặp)", summary(clean, TOPS, False)), line("Chỉ quần/chân váy (7 cặp)", summary(clean, LOWER, False))]
for fq in FREQS:
    sub = [r for r in clean if r["freq"] == fq]
    L.append(line(f"Mua online: {fq}", summary(sub, range(Q), False)))
hit = sum(h for h, _ in agree.values()); tot = sum(n for _, n in agree.values())
diff = [q for q in range(Q) if EXPERT[q][0] != EXPERT[q][1]]
same_dir = [q for q in diff if (EXPERT[q][0] > EXPERT[q][1]) == (shares(clean, [q])[0] > 0.5)]
L += ["", "Nhóm con (áo/quần, theo tần suất mua) chỉ để mô tả: 7–8 cặp hoặc ≤ 12 người, không đủ để kết luận riêng.", "",
      "## 4. Chất lượng chấm", "",
      f"- Tỉ lệ \"Ngang nhau\": {pct(S['t'], S['f'] + S['g'] + S['t'])} mọi phiếu; theo câu từ "
      f"{pct(min(counts(clean, q)[2] for q in range(Q)), len(clean))} đến {pct(max(counts(clean, q)[2] for q in range(Q)), len(clean))}.",
      f"- Độ đồng thuận Fleiss κ (3 nhãn ft3 / GỐC / ngang, {len(clean)} người × {Q} câu): {vn(fleiss(clean), 3)} "
      f"(toàn bộ {len(rows)} phiếu: {vn(fleiss(rows), 3)}).",
      f"- Đồng ý với đa số của những người còn lại (chỉ câu có đa số rõ ≥ 60%, chỉ phiếu có chọn): trung bình {pct(hit, tot)}; "
      f"trung vị theo người {pct(rate[len(rate) // 2][0], 1)}; {sum(x < 0.5 for x, _ in rate)} người dưới 50% (mức đoán bừa).",
      f"- Vị trí A/B: ft3 ở A → {pct(*pos['A'])} phiếu có chọn nghiêng ft3 ({pos['A'][0]}/{pos['A'][1]}); ft3 ở B → {pct(*pos['B'])} "
      f"({pos['B'][0]}/{pos['B'][1]}) → không thấy thiên lệch theo vị trí.",
      f"- Dò chép bài: {len(near)} cặp người lệch ≤ 2/15 câu, so với trung bình {vn(sum(null) / len(null), 1)} "
      f"(tối đa {max(null)}) nếu mỗi người chọn độc lập theo phân bố từng câu; chuỗi trả lời trùng hệt: "
      f"{sum(v for v in identical.values() if v > 1)} người. Trong {len(near)} cặp: {near_days} cặp nộp ở 2 ngày khác nhau, "
      f"{near_tie} cặp cả 2 người chọn \"Ngang nhau\" ≥ 6/15 câu (người hay chọn ngang tự nhiên giống nhau, mô hình độc lập trên không "
      f"tính) → chỉ {len(near_fast)} cặp nộp cách nhau ≤ 60 giây ("
      + ", ".join(f"{x['rid']}–{y['rid']}" for x, y in near_fast) + ") là có thể chép; bỏ người nộp sau của mỗi cặp: "
      f"% ft3 gộp {pct(S_nf['f'], S_nf['f'] + S_nf['g'])}, p (cặp) {pv(S_nf['p_item'])}.",
      f"- So với chấm mù chuyên gia (\"dùng được\", 3 người): {len(diff)} cặp chuyên gia chấm khác nhau giữa 2 model, khảo sát cùng chiều "
      f"{len(same_dir)}/{len(diff)} (câu {', '.join(str(q + 1) for q in same_dir)}; ngược: "
      f"{', '.join(str(q + 1) for q in diff if q not in same_dir)}). Hai thước đo khác nhau: \"dùng được\" là tuyệt đối, khảo sát là so sánh.",
      ""]
open(f"{out}/tom_tat.md", "w").write("\n".join(L))
print("\n".join(L))
