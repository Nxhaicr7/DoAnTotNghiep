"""Kiểm tra luật từ chối ảnh của service thử đồ (count_people): tỉ lệ từ chối NHẦM trên ảnh người thật của shop, ảnh đồ trải phẳng
(phải = 0 người), ảnh ghép 2 người (phải ≥ 2). Chỉ nạp AutoMasker (DensePose), không nạp model sinh ảnh.
  (thư mục gốc repo) ~/vton_bench/.venv_cat/bin/python scripts/tryon_eval/check_person_count.py  → results/tryon_input_check.json
"""
import json
import os
import random
import sys
import types
from collections import Counter

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../ai-services/tryon-service"))  # tryon.py
from tryon import BENCH, AutoMasker, TryOn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
N = 300


def main():
    rows = [json.loads(l) for l in open(f"{ROOT}/data/pairs_final_all.jsonl")]
    rng = random.Random(0)
    sample = rng.sample(rows, N)
    m = types.SimpleNamespace(masker=AutoMasker(densepose_ckpt=f"{BENCH}/cat_ckpt/DensePose", schp_ckpt=f"{BENCH}/cat_ckpt/SCHP",
                                                device="cuda"))
    count = lambda im: TryOn.count_people(m, im)
    person = Counter(count(Image.open(f"{ROOT}/{r['person']}").convert("RGB")) for r in sample)
    flat = Counter(count(Image.open(f"{ROOT}/{r['cloth']}").convert("RGB")) for r in sample[:100])
    pairs = Counter()
    for i in range(0, 100, 2):
        a, b = (Image.open(f"{ROOT}/{sample[j]['person']}").convert("RGB").resize((384, 512)) for j in (i, i + 1))
        canvas = Image.new("RGB", (768, 512), "white")
        canvas.paste(a, (0, 0)); canvas.paste(b, (384, 0))
        pairs[count(canvas.resize((576, 768)))] += 1  # 2 người cạnh nhau, vẫn nằm trong vùng cắt 3:4
    res = dict(person_photos={str(k): v for k, v in sorted(person.items())}, false_reject=N - person[1], n_person=N,
               flat_lay={str(k): v for k, v in sorted(flat.items())}, two_person_composite={str(k): v for k, v in sorted(pairs.items())})
    json.dump(res, open(f"{ROOT}/results/tryon_input_check.json", "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
