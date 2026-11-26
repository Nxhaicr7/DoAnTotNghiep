"""Cổng quyết định fine-tune: ckpt GỐC vs ckpt FINE-TUNE, cùng service mặc định (mask gốc, 512, 10 bước, seed 42), trên 150 ảnh wild
của chấm mù v2 (áo 50 — kiểm tra không tụt; quần 50, đầm 50 — mục tiêu cải thiện). Sinh trang chấm A/B mù cho người dùng.
Chạy: ~/vton_bench/.venv_cat/bin/python scripts/tryon_eval/eval_gate.py --ft runs/ft1/final --out results/gate_ft1
Chấm: mở <out>/ab.html, chọn trái/phải/ngang nhau/cả hai hỏng cho từng mẫu → nút "Xuất CSV" → lưu <out>/ratings.csv
Tổng hợp: python3 scripts/tryon_eval/eval_gate.py --out results/gate_ft1 --score <out>/ratings.csv
"""
import argparse, collections, csv, json, os, random, sys

ap = argparse.ArgumentParser()
ap.add_argument("--list", default=os.path.expanduser("~/vton_bench/wild150.jsonl"))
ap.add_argument("--ft", help="thư mục ckpt fine-tune (chứa unet/)")
ap.add_argument("--out", required=True)
ap.add_argument("--score", help="CSV đã chấm → in kết quả theo loại đồ")
a = ap.parse_args()

if a.score:
    key = json.load(open(f"{a.out}/key.json"))
    win = collections.defaultdict(collections.Counter)
    for r in csv.DictReader(open(a.score)):
        k = key[r["id"]]
        v = {"L": k["L"], "R": k["R"]}.get(r["choice"], r["choice"])  # L/R → orig/ft; còn lại: same / bad
        win[k["category"]][v] += 1
        win["tất cả"][v] += 1
    for cat, c in win.items():
        n = sum(c.values())
        print(f"{cat:7s} n={n:3d}  ft thắng {c['ft']:3d}  gốc thắng {c['orig']:3d}  ngang {c['same']:3d}  cả hai hỏng {c['bad']:3d}")
    raise SystemExit

items = [json.loads(l) for l in open(a.list)]
for tag, unet in (("orig", None), ("ft", a.ft)):
    d = f"{a.out}/{tag}"; os.makedirs(d, exist_ok=True)
    if all(os.path.exists(f"{d}/{it['name']}") for it in items):  # ảnh đã sinh sẵn (VD scripts/vast/gate_infer.py) → chỉ dựng trang
        continue
    import torch
    from PIL import Image
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../ai-services/tryon-service"))  # tryon.py
    from tryon import TryOn
    tr = TryOn(unet_dir=unet)
    for it in items:
        if not os.path.exists(f"{d}/{it['name']}"):
            out, _ = tr(Image.open(it["person"]).convert("RGB"), Image.open(it["cloth"]).convert("RGB"), it["category"])
            out.thumbnail((768, 1024)); out.save(f"{d}/{it['name']}", quality=92)
    del tr; torch.cuda.empty_cache()

rnd = random.Random(0)
key, rows = {}, []
for i, it in enumerate(items):
    L, R = ("orig", "ft") if rnd.random() < 0.5 else ("ft", "orig")
    key[str(i)] = dict(name=it["name"], category=it["category"], L=L, R=R)
    rows.append(f'<div class="s" data-id="{i}"><div class="imgs"><img src="{os.path.relpath(it["person"], a.out)}"><img src="{os.path.relpath(it["cloth"], a.out)}">'
                f'<img src="{L}/{it["name"]}"><img src="{R}/{it["name"]}"></div><div class="b">#{i} '
                + "".join(f'<label><input type="radio" name="c{i}" value="{v}">{t}</label>'
                          for v, t in (("L", "Trái tốt hơn"), ("R", "Phải tốt hơn"), ("same", "Ngang nhau"), ("bad", "Cả hai hỏng")))
                + "</div></div>")
json.dump(key, open(f"{a.out}/key.json", "w"), indent=0)
open(f"{a.out}/ab.html", "w").write("""<!doctype html><meta charset="utf-8"><title>Chấm A/B fine-tune</title>
<style>body{font-family:sans-serif;margin:16px;background:#fafafa}.s{background:#fff;margin:12px 0;padding:8px;border:1px solid #ddd}
.imgs{display:flex;gap:6px;flex-wrap:wrap}.imgs img{height:340px;max-width:100%;object-fit:contain}.b{margin-top:6px}label{margin-right:14px}
#bar{position:sticky;top:0;background:#fff;padding:8px;border-bottom:1px solid #ccc}</style>
<div id="bar">Cột: ảnh người | sản phẩm | KẾT QUẢ TRÁI | KẾT QUẢ PHẢI. Đã chấm <span id="n">0</span>/""" + str(len(items)) +
""" <button onclick="exp()">Xuất CSV</button></div>""" + "".join(rows) + """
<script>
const k='ab_'+location.pathname;let st={};try{st=JSON.parse(localStorage.getItem(k)||'{}')}catch(e){}
document.querySelectorAll('input').forEach(r=>{const id=r.name.slice(1);if(st[id]===r.value)r.checked=true;
r.onchange=()=>{st[id]=r.value;try{localStorage.setItem(k,JSON.stringify(st))}catch(e){};upd()}});
function upd(){document.getElementById('n').textContent=Object.keys(st).length}upd();
function exp(){let s='id,choice\\n'+Object.entries(st).map(([i,c])=>i+','+c).join('\\n');
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{type:'text/csv'}));a.download='ratings.csv';a.click()}
</script>""")
print("xong →", f"{a.out}/ab.html")
