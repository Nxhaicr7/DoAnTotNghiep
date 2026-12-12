"""Chọn 15 mẫu từ chấm mù cuối (mục 40) và ghép ảnh cho khảo sát Google Form (GỐC vs ft3_a07).
Chọn: bỏ đầm (ngoài phạm vi từ 02/11); bỏ cặp A/B gần như giống hệt (< 2% điểm ảnh lệch > 25/255 ≈ trung vị,
người làm khảo sát không có gì để so); bỏ ảnh người trông là trẻ vị thành niên; rồi lấy NGẪU NHIÊN seed 0,
8 áo + 7 quần/chân váy. Tiêu chí không nhìn model nào là A hay B → không thiên vị model.
(Bản đầu chọn "3 người chấm bất đồng nhất" → 10/15 cặp gần như y hệt, cả hai cùng hỏng một kiểu → đã bỏ.)
Ra: <out>/q01.jpg… (Người | Món đồ | A | B) + <out>/key.csv (đáp án A/B).
Chạy (thư mục gốc repo): python3 scripts/tryon_eval/make_survey_form.py results/final_blind results/khao_sat_form
"""
import csv, glob, json, os, random, sys

from PIL import Image, ImageChops, ImageDraw, ImageFont

src, out = sys.argv[1], sys.argv[2]
N_TOP, N_LOWER, MIN_DIFF = 8, 7, 0.02
EXCLUDE = {"m140", "m132"}  # ảnh người là trẻ em / trông như tuổi teen (Claude xem ảnh 05/12)
key = json.load(open(f"{src}/key.json"))
kind = {p["id"]: p["kind"] for p in map(json.loads, open(f"{src}/final_pairs.jsonl"))}
votes = {}  # (mid, label) -> số người chấm "dùng được"
for f in glob.glob(f"{src}/ratings/cham_mu_cuoi_*.csv"):
    if "codex" in f:  # bản nháp, không phải 1 trong 3 người chấm
        continue
    for r in csv.DictReader(open(f)):
        votes[r["id"], r["label"]] = votes.get((r["id"], r["label"]), 0) + int(r["usable"])

def diff(m):  # tỉ lệ điểm ảnh A, B lệch rõ
    h = ImageChops.difference(*(Image.open(f"{src}/page/img/{m}_{s}.jpg").convert("L") for s in "AB")).histogram()
    return sum(h[26:]) / sum(h)

cand = sorted(m for m in key if kind[key[m]["id"]] != "dress" and diff(m) >= MIN_DIFF)
rng = random.Random(0)
rng.shuffle(cand)
cand = [m for m in cand if m not in EXCLUDE]  # loại SAU khi xáo → thêm/bớt EXCLUDE chỉ thay đúng mẫu đó
tops = [m for m in cand if kind[key[m]["id"]] is None]
lows = [m for m in cand if kind[key[m]["id"]] is not None]
pick = tops[:N_TOP] + lows[:N_LOWER]
rng.shuffle(pick)
print("ứng viên:", len(tops), "áo,", len(lows), "quần/váy")

os.makedirs(out, exist_ok=True)
font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", 40)
H, HEAD, GAP = 640, 70, 16
with open(f"{out}/key.csv", "w", newline="") as fk:
    w = csv.writer(fk)
    w.writerow(["cau", "mid", "id", "loai", "A", "B", "phieu_A", "phieu_B"])
    for i, m in enumerate(pick, 1):
        tiles = []
        for s, name in (("p", "Người"), ("c", "Món đồ"), ("A", "A"), ("B", "B")):
            im = Image.open(f"{src}/page/img/{m}_{s}.jpg").convert("RGB")
            tiles.append((im.resize((round(im.width * H / im.height), H)), name))
        canvas = Image.new("RGB", (sum(t.width for t, _ in tiles) + GAP * 3, H + HEAD), "white")
        d, x = ImageDraw.Draw(canvas), 0
        for t, name in tiles:
            canvas.paste(t, (x, HEAD))
            d.text((x + t.width // 2, HEAD // 2), name, fill="black", font=font, anchor="mm")
            x += t.width + GAP
        canvas.save(f"{out}/q{i:02d}.jpg", quality=90)
        w.writerow([f"q{i:02d}", m, key[m]["id"], kind[key[m]["id"]] or "top",
                    key[m]["A"], key[m]["B"], votes[m, "A"], votes[m, "B"]])
print("xong", len(pick), "ảnh →", out)
