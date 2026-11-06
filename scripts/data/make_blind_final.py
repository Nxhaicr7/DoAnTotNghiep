"""Trang CHẤM MÙ CUỐI (PROJECT_STATUS mục 39): ckpt GỐC vs ckpt của đồ án (wise_ft3/a07) trên bộ ảnh mới (final_pairs.jsonl).

Giống chấm mù v2 (make_blind_v2.py): mỗi mẫu = ảnh người + ảnh đồ + 2 kết quả (nhãn A/B, thứ tự ngẫu nhiên từng mẫu, không hiện tên).
Bấm "Dùng được" / "Không" (không: đổi mặt, sai món, sai màu/dáng rõ, vỡ hình). Điểm lưu localStorage (khoá riêng "blind_final",
không lẫn với v2), xuất CSV. Khoá nhãn → model ở key.json, nằm NGOÀI thư mục gửi người chấm.

    python3 scripts/data/make_blind_final.py                                   # → results/final_blind/page/ (gửi thư mục này) + key.json
    python3 scripts/data/make_blind_final.py --score "results/final_blind/ratings/*.csv"
Điểm: mỗi ảnh "dùng được" nếu QUÁ NỬA người chấm nói dùng được (hoà → không); khoảng tin cậy 95% Wilson;
so GỐC vs ft3_a07 trên cùng mẫu bằng McNemar chính xác (chỉ đếm mẫu hai model khác kết quả).
"""
import argparse, collections, csv, glob, json, math, os, random

from PIL import Image

D = "results/final_blind"
MODELS = ["goc", "ft3_a07"]
H = 640
SUB = {"upper": "Áo", "pants": "Quần dài", "skirt": "Chân váy", "shorts": "Quần short", "dress": "Đầm"}
GROUP = {"upper": "Áo", "pants": "Quần/chân váy", "skirt": "Quần/chân váy", "shorts": "Quần/chân váy", "dress": "Đầm"}


def thumb(src, dst):
    if not os.path.exists(dst):
        im = Image.open(src).convert("RGB")
        im.resize((round(im.width * H / im.height), H), Image.LANCZOS).save(dst, quality=90)


def build(a):
    rng = random.Random(a.seed)
    page = f"{D}/page"
    os.makedirs(f"{page}/img", exist_ok=True)
    samples, key = [], {}
    for n, line in enumerate(open(f"{D}/final_pairs.jsonl")):
        s = json.loads(line)
        sid = f"m{n:03d}"  # id trung tính: không lộ nguồn sản phẩm
        order = MODELS[:]; rng.shuffle(order)
        key[sid] = dict(zip("AB", order), id=s["id"])
        thumb(s["person"], f"{page}/img/{sid}_p.jpg")
        thumb(s["cloth"], f"{page}/img/{sid}_c.jpg")
        for lab, m in zip("AB", order):
            thumb(f"{D}/out/{m}/{s['id']}.jpg", f"{page}/img/{sid}_{lab}.jpg")
        samples.append(dict(id=sid, cat=SUB[s["sub"]], labs="AB"))
    rng.shuffle(samples)
    json.dump(key, open(f"{D}/key.json", "w"), indent=1)
    html = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chấm mù cuối</title><style>
:root{--bg:#fafafa;--fg:#111;--card:#fff;--ok:#1a7f37;--no:#cf222e;--mut:#666}
@media (prefers-color-scheme:dark){:root{--bg:#111;--fg:#eee;--card:#1c1c1c;--mut:#aaa}}
body{background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;margin:0;padding:12px}
.s{background:var(--card);border-radius:10px;padding:10px;margin:0 0 14px}.row{display:flex;gap:8px;overflow-x:auto}
.c{flex:0 0 auto;text-align:center}.c img{height:340px;border-radius:6px;display:block;cursor:zoom-in}
.b{margin-top:4px;display:flex;gap:4px;justify-content:center}button{padding:4px 10px;border-radius:6px;border:1px solid #888;background:none;color:var(--fg);cursor:pointer}
button.ok.on{background:var(--ok);color:#fff}button.no.on{background:var(--no);color:#fff}
#bar{position:sticky;top:0;background:var(--bg);padding:6px 0;z-index:2}small{color:var(--mut)}</style></head><body>
<div id="bar"><b>Chấm mù — "Dùng được" hay "Không"</b> (Không = đổi mặt, sai món, sai màu/dáng rõ, vỡ hình) · <span id="prog"></span>
<button onclick="exp()">Xuất CSV</button> <small>Bấm vào ảnh để xem cỡ lớn.</small></div><div id="list"></div><script>
const S=__SAMPLES__; const K="blind_final"; let R={}; try{R=JSON.parse(localStorage.getItem(K)||"{}")}catch(e){}
function save(){try{localStorage.setItem(K,JSON.stringify(R))}catch(e){} prog()}
function prog(){let n=0,t=0;S.forEach(s=>[...s.labs].forEach(l=>{t++; if(R[s.id+"_"+l])n++}));document.getElementById("prog").textContent=n+"/"+t+" ảnh đã chấm"}
function set(id,l,v){R[id+"_"+l]=v;save();render1(id)}
function render1(id){const s=S.find(x=>x.id==id);[...s.labs].forEach(l=>{const v=R[id+"_"+l];
 document.getElementById(id+l+"o").className="ok"+(v=="1"?" on":"");document.getElementById(id+l+"n").className="no"+(v=="0"?" on":"")})}
const L=document.getElementById("list");S.forEach((s,i)=>{let h=`<div class="s"><small>#${i+1} · ${s.cat} · ${s.id}</small><div class="row">
<div class="c"><img src="img/${s.id}_p.jpg" loading="lazy" onclick="window.open(this.src)"><small>Người</small></div><div class="c"><img src="img/${s.id}_c.jpg" loading="lazy" onclick="window.open(this.src)"><small>Đồ</small></div>`;
[...s.labs].forEach(l=>{h+=`<div class="c"><img src="img/${s.id}_${l}.jpg" loading="lazy" onclick="window.open(this.src)"><b>${l}</b><div class="b">
<button id="${s.id}${l}o" class="ok" onclick="set('${s.id}','${l}','1')">Dùng được</button><button id="${s.id}${l}n" class="no" onclick="set('${s.id}','${l}','0')">Không</button></div></div>`});
L.insertAdjacentHTML("beforeend",h+"</div></div>");render1(s.id)});prog();
function exp(){const who=prompt("Tên người chấm:")||"";let c="rater,id,label,usable\\n";Object.entries(R).forEach(([k,v])=>{const i=k.lastIndexOf("_");c+=who+","+k.slice(0,i)+","+k.slice(i+1)+","+v+"\\n"});
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([c],{type:"text/csv"}));a.download="cham_mu_cuoi_"+who+".csv";a.click()}
</script></body></html>"""
    open(f"{page}/index.html", "w").write(html.replace("__SAMPLES__", json.dumps(samples, ensure_ascii=False)))
    print("đã tạo", len(samples), "mẫu →", f"{page}/index.html")


def wilson(k, n, z=1.96):
    if not n:
        return "–"
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{100 * p:.0f}% [{100 * (c - h):.0f}–{100 * (c + h):.0f}] ({k}/{n})"


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def score(a):
    key = json.load(open(f"{D}/key.json"))
    row = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/final_pairs.jsonl")}
    votes = collections.defaultdict(list); raters = set()
    for fn in sorted(set(sum([glob.glob(x) for x in a.score.split(",")], []))):
        for r in csv.DictReader(open(fn)):
            raters.add(r.get("rater") or os.path.basename(fn))
            votes[(r["id"], key[r["id"]][r["label"]])].append(int(r["usable"]))
    ok = {k: sum(v) * 2 > len(v) for k, v in votes.items()}
    print(f"Số người chấm: {len(raters)} ({', '.join(sorted(raters))}); dùng được = quá nửa số người chấm (hoà → không)\n")
    # dòng cuối: chỉ ảnh người Tstars — ảnh người từ shop (8 mẫu chân váy) cùng studio với dữ liệu train, có thể thiên về ft3
    groups = [("Tất cả", lambda r: True)] + [(g, lambda r, g=g: GROUP[r["sub"]] == g) for g in dict.fromkeys(GROUP.values())] + \
             [(f"  {SUB[s]}", lambda r, s=s: r["sub"] == s) for s in ("pants", "skirt", "shorts")] + \
             [("Chỉ người Tstars", lambda r: r["person_source"] == "tstars")]
    print("| Nhóm | GỐC | ft3_a07 (đồ án) | GỐC✓ ft3✗ | GỐC✗ ft3✓ | McNemar p |\n|---|---|---|---|---|---|")
    for name, f in groups:
        ids = [s for s in key if f(row[key[s]["id"]]) and all((s, m) in ok for m in MODELS)]
        k = {m: sum(ok[(s, m)] for s in ids) for m in MODELS}
        b = sum(ok[(s, "goc")] and not ok[(s, "ft3_a07")] for s in ids); c = sum(ok[(s, "ft3_a07")] and not ok[(s, "goc")] for s in ids)
        print(f"| {name} | {wilson(k['goc'], len(ids))} | {wilson(k['ft3_a07'], len(ids))} | {b} | {c} | {mcnemar(b, c):.3f} |")
    multi = [v for v in votes.values() if len(v) >= 2]
    if multi:
        print(f"\nĐồng ý hoàn toàn giữa người chấm: {100 * sum(len(set(v)) == 1 for v in multi) / len(multi):.0f}% trên {len(multi)} ảnh")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--score")
    a = ap.parse_args()
    score(a) if a.score else build(a)
