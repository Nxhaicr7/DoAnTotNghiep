#!/bin/bash
# Tính lại Bảng 3.4 (SSIM/LPIPS DressCode 300 cặp) từ ảnh đã sinh còn trên máy, KHÔNG sinh lại ảnh.
# Dùng evaluation.py CHÍNH THỨC của DeCo-VTON (~/vton_bench/deco_src), giống scripts/vast/dc_eval.sh nhưng chạy local.
# Ảnh sinh: results/dc_local/<tag>/dresscode-512/paired/<loại>/, ảnh thật: results/dc_local/gt (evaluation.py dùng gt_512 đã resize).
# tag: orig = Gốc, a07 = ft2 trộn α 0,7, ft3_final = ft3, wise_ft3_a07 = ft3_a07. Cột ft2 thô không có ảnh local.
#   bash scripts/tryon_eval/dc_eval_local.sh   → results/dc_local/<tag>/metrics.txt  (PyTorch-FID | Clean-FID | Clean-KID | PSNR | SSIM | LPIPS)
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY=~/vton_bench/.venv_deco/bin/python
for tag in orig a07 ft3_final wise_ft3_a07; do
  out=$ROOT/results/dc_local/$tag/metrics.txt
  : > "$out"
  for c in upper_body lower_body dresses; do
    (cd ~/vton_bench/deco_src && $PY evaluation.py --gt_folder "$ROOT/results/dc_local/gt" \
       --pred_folder "$ROOT/results/dc_local/$tag/dresscode-512/paired/$c" --paired) 2>&1 \
      | grep -E "^\| +[0-9]" | sed "s/^/$c /" >> "$out"
  done
  echo "== $tag"; cat "$out"
done
