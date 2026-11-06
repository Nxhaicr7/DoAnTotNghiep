"""Trang CHẤM MÙ v2 (12/10) cho ảnh đời thường — các ứng viên chạy được trên 8 GB, tiêu chí "DÙNG ĐƯỢC / KHÔNG".

Mỗi mẫu: ảnh người + ảnh đồ + kết quả của các model (thứ tự ngẫu nhiên, nhãn A/B/C/D, không hiện tên). Với mỗi kết quả bấm
"Dùng được" hoặc "Không" (không: đổi mặt, sai món, sai màu/dáng rõ, vỡ hình). Điểm lưu localStorage, xuất CSV.
Khoá nhãn → model ở key.json (không nhúng vào trang). Mobile-VTON chỉ có ở mẫu áo.

    python3 make_blind_v2.py --results ~/vton_bench/res/wild --data compare_data/wild --out results/blind_v2
    python3 make_blind_v2.py --score "results/blind_v2/ratings/*.csv" --out results/blind_v2   # nhiều file, cách nhau dấu phẩy hoặc glob
"""
import argparse, collections, csv, json, os, random

from PIL import Image

MODELS = {"catvton": "catvton_512_s10", "deco": "deco_512_s10", "fastfit": "fastfit_1024_s10", "mobile": "mobile_1024_s8"}
H = 512
CN = {"upper": "Áo", "lower": "Quần/chân váy", "dress": "Đầm"}


def thumb(src, dst):
    if not os.path.exists(dst):
        im = Image.open(src).convert("RGB")
        im.resize((round(im.width * H / im.height), H), Image.LANCZOS).save(dst, quality=88)


def build(a):
    rng = random.Random(a.seed)
    os.makedirs(f"{a.out}/img", exist_ok=True)
    samples, key = [], {}
    for line in open(f"{a.data}/wild.jsonl"):
        s = json.loads(line)
        outs = {m: f"{a.results}/{d}/{s['id']}.jpg" for m, d in MODELS.items() if os.path.exists(f"{a.results}/{d}/{s['id']}.jpg")}
        if len(outs) < 2:
            continue
        order = list(outs); rng.shuffle(order)
        labs = "ABCD"[:len(order)]
        key[s["id"]] = dict(zip(labs, order))
        thumb(f"{a.data}/{s['person']}", f"{a.out}/img/{s['id']}_p.jpg")
        thumb(f"{a.data}/{s['cloth']}", f"{a.out}/img/{s['id']}_c.jpg")
        for lab, m in zip(labs, order):
            thumb(outs[m], f"{a.out}/img/{s['id']}_{lab}.jpg")
        samples.append(dict(id=s["id"], cat=s["category"], labs=labs))
    rng.shuffle(samples)
    json.dump(key, open(f"{a.out}/key.json", "w"), indent=1)
    html = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chấm mù v2</title><style>
:root{--bg:#fafafa;--fg:#111;--card:#fff;--ok:#1a7f37;--no:#cf222e;--mut:#666}
@media (prefers-color-scheme:dark){:root{--bg:#111;--fg:#eee;--card:#1c1c1c;--mut:#aaa}}
body{background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;margin:0;padding:12px}
.s{background:var(--card);border-radius:10px;padding:10px;margin:0 0 14px}.row{display:flex;gap:8px;overflow-x:auto}
.c{flex:0 0 auto;text-align:center}.c img{height:300px;border-radius:6px;display:block}
.b{margin-top:4px;display:flex;gap:4px;justify-content:center}button{padding:4px 10px;border-radius:6px;border:1px solid #888;background:none;color:var(--fg);cursor:pointer}
button.ok.on{background:var(--ok);color:#fff}button.no.on{background:var(--no);color:#fff}
#bar{position:sticky;top:0;background:var(--bg);padding:6px 0;z-index:2}small{color:var(--mut)}</style></head><body>
<div id="bar"><b>Chấm mù — "Dùng được" hay "Không"</b> (Không = đổi mặt, sai món, sai màu/dáng rõ, vỡ hình) · <span id="prog"></span>
<button onclick="exp()">Xuất CSV</button></div><div id="list"></div><script>
const S=__SAMPLES__, CN=__CN__; const K="blind_v2"; let R={}; try{R=JSON.parse(localStorage.getItem(K)||"{}")}catch(e){}
function save(){try{localStorage.setItem(K,JSON.stringify(R))}catch(e){} prog()}
function prog(){let n=0,t=0;S.forEach(s=>[...s.labs].forEach(l=>{t++; if(R[s.id+"_"+l])n++}));document.getElementById("prog").textContent=n+"/"+t+" ảnh đã chấm"}
function set(id,l,v){R[id+"_"+l]=v;save();render1(id)}
function render1(id){const s=S.find(x=>x.id==id);[...s.labs].forEach(l=>{const v=R[id+"_"+l];
 document.getElementById(id+l+"o").className="ok"+(v=="1"?" on":"");document.getElementById(id+l+"n").className="no"+(v=="0"?" on":"")})}
const L=document.getElementById("list");S.forEach((s,i)=>{let h=`<div class="s"><small>#${i+1} · ${CN[s.cat]} · ${s.id}</small><div class="row">
<div class="c"><img src="img/${s.id}_p.jpg" loading="lazy"><small>Người</small></div><div class="c"><img src="img/${s.id}_c.jpg" loading="lazy"><small>Đồ</small></div>`;
[...s.labs].forEach(l=>{h+=`<div class="c"><img src="img/${s.id}_${l}.jpg" loading="lazy"><b>${l}</b><div class="b">
<button id="${s.id}${l}o" class="ok" onclick="set('${s.id}','${l}','1')">Dùng được</button><button id="${s.id}${l}n" class="no" onclick="set('${s.id}','${l}','0')">Không</button></div></div>`});
L.insertAdjacentHTML("beforeend",h+"</div></div>");render1(s.id)});prog();
function exp(){let c="id,label,usable\\n";Object.entries(R).forEach(([k,v])=>{const i=k.lastIndexOf("_");c+=k.slice(0,i)+","+k.slice(i+1)+","+v+"\\n"});
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([c],{type:"text/csv"}));a.download="ratings.csv";a.click()}
</script></body></html>"""
    html = html.replace("__SAMPLES__", json.dumps(samples)).replace("__CN__", json.dumps(CN, ensure_ascii=False))
    open(f"{a.out}/index.html", "w").write(html)
    print("đã tạo", len(samples), "mẫu →", f"{a.out}/index.html")


def score(a):
    """Gộp 1 hoặc nhiều file CSV (cột rater nếu có) → tỉ lệ "dùng được" theo model × loại đồ + mức đồng ý giữa người chấm."""
    import glob
    key = json.load(open(f"{a.out}/key.json"))
    cat = {json.loads(l)["id"]: json.loads(l)["category"] for l in open("compare_data/wild/wild.jsonl")}
    t = collections.defaultdict(lambda: [0, 0]); votes = collections.defaultdict(list); raters = set()
    for fn in sorted(set(sum([glob.glob(x) for x in a.score.split(",")], []))):
        for r in csv.DictReader(open(fn)):
            who = r.get("rater") or os.path.basename(fn)
            raters.add(who)
            m = key[r["id"]][r["label"]]; u = int(r["usable"])
            votes[(r["id"], r["label"])].append(u)
            for k in [(m, "all"), (m, cat[r["id"]])]:
                t[k][0] += u; t[k][1] += 1
    print(f"Số người chấm: {len(raters)} ({', '.join(sorted(raters))})\n")
    print("| Model | Tất cả | Áo | Quần/chân váy | Đầm |\n|---|---|---|---|---|")
    for m in MODELS:
        cells = [f"{100 * t[(m, c)][0] / t[(m, c)][1]:.0f}% ({t[(m, c)][1]})" if t[(m, c)][1] else "–" for c in ["all", "upper", "lower", "dress"]]
        print(f"| {m} | " + " | ".join(cells) + " |")
    multi = [v for v in votes.values() if len(v) >= 2]
    if multi:
        agree = sum(1 for v in multi if len(set(v)) == 1) / len(multi)
        print(f"\nĐồng ý hoàn toàn giữa người chấm: {100 * agree:.0f}% trên {len(multi)} ảnh có ≥ 2 người chấm")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results"); ap.add_argument("--data"); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--score")
    a = ap.parse_args()
    score(a) if a.score else build(a)
