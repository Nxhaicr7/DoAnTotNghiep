"""Tách tập validation từ tập train VITON-HD (VITON-HD không có sẵn tập val), không sao chép ảnh.

Tập test chỉ dùng MỘT lần ở cuối; chọn epoch tốt nhất phải dựa trên tập val, không dùng tập test
(nếu không là "nhìn đáp án" khi chọn model). Lấy ngẫu nhiên --n_val cặp (seed cố định) ra khỏi train:
  <train_root>/train_pairs.txt (các cặp còn lại) + train/ -> symlink tới <data>/train
  <val_root>/test_pairs.txt (các cặp val) + test/ chứa symlink tới thư mục ảnh train và file caption train
    -> inference.py, run_eval.sh, compute_metrics.py đọc val y như đọc tập test, không phải sửa code.
"""
import argparse
import os
import random

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="thư mục VITON-HD (có train_pairs.txt, train/)")
p.add_argument("--train_root", required=True)
p.add_argument("--val_root", required=True)
p.add_argument("--n_val", type=int, default=200)
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

with open(os.path.join(args.data, "train_pairs.txt")) as f:
    lines = [line for line in f if line.strip()]
val_idx = set(random.Random(args.seed).sample(range(len(lines)), args.n_val))
train = [line for i, line in enumerate(lines) if i not in val_idx]
val = [line for i, line in enumerate(lines) if i in val_idx]
assert not {l.split()[0] for l in train} & {l.split()[0] for l in val}  # không ảnh người nào nằm ở cả hai

src = os.path.abspath(os.path.join(args.data, "train"))
os.makedirs(args.train_root, exist_ok=True)
with open(os.path.join(args.train_root, "train_pairs.txt"), "w") as f:
    f.writelines(train)
if not os.path.lexists(os.path.join(args.train_root, "train")):
    os.symlink(src, os.path.join(args.train_root, "train"))

val_test = os.path.join(args.val_root, "test")
os.makedirs(val_test, exist_ok=True)
with open(os.path.join(args.val_root, "test_pairs.txt"), "w") as f:
    f.writelines(val)
links = {name: name for name in ("image", "cloth", "image-densepose", "agnostic-mask")}
links["vitonhd_test_tagged.json"] = "vitonhd_train_tagged.json"  # caption của ảnh val nằm trong file train
for dst, name in links.items():
    if not os.path.lexists(os.path.join(val_test, dst)):
        os.symlink(os.path.join(src, name), os.path.join(val_test, dst))
print(f"train: {len(train)} cặp -> {args.train_root} | val: {len(val)} cặp -> {args.val_root}")
