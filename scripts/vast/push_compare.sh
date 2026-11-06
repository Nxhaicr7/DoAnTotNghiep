#!/usr/bin/env bash
# Chạy trên MÁY CỦA BẠN, sau scripts/data/make_compare_sets.py. Đẩy dữ liệu so sánh 3 model (~1 GB) và scripts
# lên máy Vast. compare_data toàn symlink → rsync -L chép nội dung thật.
# Cách dùng: bash scripts/vast/push_compare.sh <PORT> <IP>
set -euo pipefail

PORT=$1
HOST=$2
ROOT=$(cd "$(dirname "$0")/../.." && pwd)

rsync -aL --info=progress2 -e "ssh -p $PORT" "$ROOT/compare_data/" "root@$HOST:/workspace/compare_data/"
rsync -a -e "ssh -p $PORT" --exclude __pycache__ "$ROOT/scripts/vast/" "root@$HOST:/workspace/scripts/"
echo "Xong. Trên máy Vast (tmux): bash /workspace/scripts/setup_all.sh && SMOKE=1 bash /workspace/scripts/run_compare.sh"
