#!/usr/bin/env bash
# Chạy trên MÁY VAST sau run_compare.sh: FID / KID (clean-fid, cùng compute_fid.py đã dùng cho baseline) cho phần
# DressCode, theo từng loại đồ (100 ảnh — FID ít tin cậy, xem KID) và gộp cả 3 loại (300 ảnh) cho mỗi model.
set -uo pipefail

WORK=${WORK:-/workspace}
OUT=$WORK/results/compare/dc
source "$WORK/venv/bin/activate"
for model in idm catvton fastfit; do
  all=$(mktemp -d)
  for cat in upper_body lower_body dresses; do
    python "$WORK/scripts/compute_fid.py" --pred_dir "$OUT/$model/$cat" --gt_dir "$WORK/compare_data/dc/gt" \
      --out "$OUT/fid_${model}_${cat}.json" > /dev/null
    for f in "$OUT/$model/$cat"/*.jpg; do ln -s "$(readlink -f "$f")" "$all/$(basename "$f")"; done
  done
  python "$WORK/scripts/compute_fid.py" --pred_dir "$all" --gt_dir "$WORK/compare_data/dc/gt" \
    --out "$OUT/fid_${model}_all.json" > /dev/null
  rm -rf "$all"
done
python - "$OUT" <<'EOF'
import glob, json, os, sys
for f in sorted(glob.glob(os.path.join(sys.argv[1], "fid_*.json"))):
    m = json.load(open(f))
    print(f"{os.path.basename(f)[4:-5]:24s} n={m['n_images']:4d}  FID={m['fid']:7.2f}  KIDx1000={m['kid_x1000']:7.2f}")
EOF
