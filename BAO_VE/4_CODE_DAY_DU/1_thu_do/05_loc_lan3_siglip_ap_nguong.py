"""Lọc lần 3: dùng xác suất SigLIP (classify_siglip.py) trên pairs_clean.jsonl → pairs_final.jsonl / pairs_final_rejected.jsonl.
Ngưỡng chọn theo kiểm mắt 15/10 (top-40 mỗi loại):
- cloth_multi   : P(nhiều món) ≥ 0.9 (dưới mức đó lẫn nhiều áo đơn lẻ)
- cloth_detail  : P(cận vải/chi tiết) ≥ 0.1
- person_notperson : P(người mặc) < 0.36 (áo treo/trải phẳng, cận vải cắt cổ; quần chụp từ eo xuống ≥ 0.38 vẫn giữ)
- cloth_person  : ảnh ĐỒ có P(người mặc) ≥ 0.5 (thêm 21/10, kiểm mắt top-32 + vùng 0,3–0,6: ảnh người cắt từ eo/chân mà keypoint không
  bắt, và TRANG CHỮ "customer center"/"washing tip" của 29CM; dưới 0,5 đa số là đồ trải phẳng thật)
Chạy: apply_siglip_filter.py <root> ..."""
import json, sys
from collections import Counter

tot = Counter()
for root in sys.argv[1:]:
    sg = json.load(open(f"{root}/siglip_cache.json"))
    n = Counter()
    with open(f"{root}/pairs_final.jsonl", "w") as ok, open(f"{root}/pairs_final_rejected.jsonl", "w") as bad:
        for l in open(f"{root}/pairs_clean.jsonl"):
            p = json.loads(l); c = sg["cloth"][p["cloth"]]; pe = sg["person"][p["person"]]
            r = "cloth_multi" if c[1] >= 0.9 else "cloth_detail" if c[2] >= 0.1 else "person_notperson" if pe[0] < 0.36 else "cloth_person" if c[3] >= 0.5 else None
            n[r or "ok"] += 1
            (bad if r else ok).write(json.dumps(dict(p, **({"reason": r} if r else {})), ensure_ascii=False) + "\n")
    print(root, dict(n)); tot.update(n)
print("TỔNG", dict(tot))
