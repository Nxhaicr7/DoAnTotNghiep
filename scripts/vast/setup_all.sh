#!/usr/bin/env bash
# Chạy trên MÁY VAST (máy mới). Cài cả 3 model cho thí nghiệm so sánh, nhanh nhất có thể:
# setup_env.sh (IDM-VTON, tải ~28 GB) và setup_catvton.sh chạy SONG SONG (venv riêng, không đụng nhau),
# xong mới chạy setup_compare.sh (cần venv của cả hai). Log từng phần ở /workspace/setup_*.log.
set -euo pipefail

WORK=${WORK:-/workspace}
S=$WORK/scripts
command -v uv >/dev/null || pip install -q uv  # cài trước một lần, tránh 2 tiến trình cùng cài

bash "$S/setup_env.sh" > "$WORK/setup_idm.log" 2>&1 &
p1=$!
bash "$S/setup_catvton.sh" > "$WORK/setup_catvton.log" 2>&1 &
p2=$!
ok=1
wait $p1 || { echo "setup_env.sh LỖI — xem $WORK/setup_idm.log"; tail -n 20 "$WORK/setup_idm.log"; ok=0; }
wait $p2 || { echo "setup_catvton.sh LỖI — xem $WORK/setup_catvton.log"; tail -n 20 "$WORK/setup_catvton.log"; ok=0; }
[ $ok = 1 ] || exit 1
bash "$S/setup_compare.sh" 2>&1 | tee "$WORK/setup_compare.log"
