#!/usr/bin/env bash
# Chạy trên MÁY CỦA BẠN. Đẩy N mẫu train VITON-HD đầu tiên (mặc định 200, ~60 MB) lên máy Vast,
# đủ để đo chi phí fine-tune ở decision gate. Không đẩy cả 4,7 GB.
# Cách dùng: N=200 bash scripts/vast/push_train_subset.sh <PORT> <IP>
set -euo pipefail

PORT=$1
HOST=$2
N=${N:-200}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SRC=$ROOT/zalando-hd-resized
LIST=$(mktemp)
trap 'rm -f "$LIST"' EXIT

head -n "$N" "$SRC/train_pairs.txt" > "$LIST.pairs"
while read -r im _; do
  echo "train/image/$im"
  echo "train/cloth/$im"
  echo "train/image-densepose/$im"
  echo "train/agnostic-mask/${im%.jpg}_mask.png"
done < "$LIST.pairs" > "$LIST"

ssh -p "$PORT" "root@$HOST" "mkdir -p /workspace/VITON-HD_train_subset"
rsync -a --info=progress2 -e "ssh -p $PORT" --files-from="$LIST" "$SRC/" "root@$HOST:/workspace/VITON-HD_train_subset/"
rsync -a -e "ssh -p $PORT" "$LIST.pairs" "root@$HOST:/workspace/VITON-HD_train_subset/train_pairs.txt"
rsync -a -e "ssh -p $PORT" --exclude __pycache__ "$ROOT/scripts/vast/" "root@$HOST:/workspace/scripts/"
rm -f "$LIST.pairs"
echo "Xong. Tiếp theo trên máy Vast: bash /workspace/scripts/run_decision_gate.sh"
