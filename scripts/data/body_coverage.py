"""Đo mức da lộ ra trên tay/chân và hướng người (trước/sau) cho từng ảnh người — dùng chung cho 2 việc:
  (1) lọc dữ liệu ft2: áo cộc tay mà cẳng tay bị vải che (mặc lớp trong dài tay), quần dài mà ống chân lộ da (cặp sai đồ),
      ảnh chụp từ sau lưng;
  (2) cổng so model: trên ảnh SINH RA — thử quần mà ra chân trần, thử áo cộc mà còn tay dài.
Cách đo: DensePose cho vùng cơ thể (cẳng tay 19–22, đùi 7–10, ống chân 11–14, thân 1–2), SCHP (LIP + ATR) cho điểm ảnh là DA
(tay: LIP 14/15, ATR 14/15; chân: LIP 16/17, ATR 12/13). Tỉ lệ da = số điểm da / số điểm của vùng đó.
Hướng: DensePose tách mỗi phần thành 2 mặt (thân 1|2, đùi 7,8|9,10, ống chân 11,12|13,14) → ghi tỉ lệ mặt thứ nhất (*_a);
mặt nào là "trước" thì xác định bằng thống kê trên dữ liệu (đa số ảnh shop chụp trước).
Ghi <out.json> {đường dẫn: {...}}; chạy lại thì bỏ qua ảnh đã có.
Chạy: ~/vton_bench/.venv_cat/bin/python scripts/data/body_coverage.py out.json 'train_data/deco512/*/person.jpg' ...
"""
import glob, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../ai-services/tryon-service"))
import numpy as np
from PIL import Image

from tryon import BENCH  # noqa: F401 (sys.path cho thirdparty)
from thirdparty.cloth_masker import AutoMasker

out = sys.argv[1]
paths = sorted({p for g in sys.argv[2:] for p in glob.glob(g)})
res = json.load(open(out)) if os.path.exists(out) else {}
todo = [p for p in paths if p not in res]
print(f"{len(paths)} ảnh, cần đo {len(todo)}", flush=True)
masker = AutoMasker(densepose_ckpt=f"{BENCH}/cat_ckpt/DensePose", schp_ckpt=f"{BENCH}/cat_ckpt/SCHP", device="cuda")


def frac(region, skin):
    n = int(region.sum())
    return n / region.size, (round(float(skin[region].mean()), 3) if n else None)


for n, p in enumerate(todo):
    try:
        r = masker.preprocess_image(Image.open(p).convert("RGB"))
    except Exception as e:  # không thấy người / ảnh hỏng
        res[p] = dict(err=str(e)[:80]); continue
    lip = np.asarray(r["schp_lip"]); atr = np.asarray(r["schp_atr"])
    dp = np.asarray(r["densepose"].resize(r["schp_lip"].size, Image.NEAREST))  # DensePose có thể ra khác kích thước
    arm_skin = np.isin(lip, [14, 15]) | np.isin(atr, [14, 15])
    leg_skin = np.isin(lip, [16, 17]) | np.isin(atr, [12, 13])
    d = {}
    for name, ids, skin in [("forearm", [19, 20, 21, 22], arm_skin), ("thigh", [7, 8, 9, 10], leg_skin), ("shin", [11, 12, 13, 14], leg_skin)]:
        px, sk = frac(np.isin(dp, ids), skin)
        d[f"{name}_px"], d[f"{name}_skin"] = round(px, 4), sk
    for name, a, b in [("torso", [1], [2]), ("legs", [7, 8, 11, 12], [9, 10, 13, 14])]:
        na, nb = int(np.isin(dp, a).sum()), int(np.isin(dp, b).sum())
        d[f"{name}_a"] = round(na / (na + nb), 3) if na + nb else None
        d[f"{name}_n"] = round((na + nb) / dp.size, 4)  # diện tích (thêm 21/10: hướng chỉ tin được khi vùng đủ lớn)
    res[p] = d
    if n % 200 == 0:
        json.dump(res, open(out, "w")); print(f"{n}/{len(todo)}", flush=True)
json.dump(res, open(out, "w"))
print("xong", flush=True)
