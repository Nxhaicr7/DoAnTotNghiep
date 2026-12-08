"""Cổng so model TỰ ĐỘNG trên 150 ảnh wild (không cần người chấm) — đo 2 lỗi đã thấy ở ft1 (PROJECT_STATUS mục 27–28):
  - tay_dai_con_lai: thử áo CỘC tay (21 mẫu, nhãn tay `results/tryon_shape_mask/labels_sleeve_upper.json`) mà cẳng tay ảnh sinh
    gần như không lộ da (forearm_skin < 0,3) → model giữ tay áo dài cũ.
  - chan_tran: thử quần DÀI (kind=pants, hem=maxi — 14 mẫu, `labels_kind_hem.json`) mà đùi/ống chân ảnh sinh lộ da > 0,5 → model xoá quần.
Số đo da lấy từ scripts/data/body_coverage.py chạy trên <gate>/<tag>/*.jpg. Kiểm lại trên ft1 (21/10): khớp đúng các ca nhìn mắt
(tay dài #11, #33; chân trần #52, #54).
Chạy: python3 scripts/tryon_eval/gate_metrics.py results/gate_ft1 orig final
"""
import json, sys

gate, tags = sys.argv[1], sys.argv[2:]
items = [json.loads(l) for l in open("scripts/bench/vton_bench/wild150.jsonl")]
kind = json.load(open("results/tryon_shape_mask/labels_kind_hem.json"))
sleeve = json.load(open("results/tryon_shape_mask/labels_sleeve_upper.json"))
cov = json.load(open(f"{gate}/body_coverage.json"))
short = [(i, x["name"]) for i, x in enumerate(items) if sleeve.get(x["name"]) == "short"]
pants = [(i, x["name"]) for i, x in enumerate(items) if kind.get(x["name"]) == {"kind": "pants", "hem": "maxi"}]
for tag in tags:
    c = lambda n: cov[f"{gate}/{tag}/{n}"]
    sl = [i for i, n in short if c(n).get("forearm_skin") is not None and c(n)["forearm_skin"] < 0.3]
    bl = [i for i, n in pants if max(c(n).get("shin_skin") or 0, c(n).get("thigh_skin") or 0) > 0.5]
    print(f"{tag:12s} tay_dai_con_lai {len(sl)}/{len(short)} {sl}   chan_tran {len(bl)}/{len(pants)} {bl}")
