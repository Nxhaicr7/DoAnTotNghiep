#!/usr/bin/env bash
# Chạy trên MÁY VAST. Tạo tập pilot H&M (T-shirt + Trousers) và đo baseline zero-shot SigLIP2
# cho vài kích cỡ model, trên split val và test.
set -euo pipefail

WORK=${WORK:-/workspace}
OUT=$WORK/results/siglip_zeroshot
MODELS=${MODELS:-"google/siglip2-base-patch16-256 google/siglip2-large-patch16-256 google/siglip2-so400m-patch14-384"}

[ -f "$WORK/hm/pilot/pilot.csv" ] || python3 "$WORK/scripts/hm_make_pilot.py"

# venv riêng: SigLIP2 cần transformers mới (>= 4.49)
if [ ! -d "$WORK/venv_siglip" ]; then
  uv venv -p 3.11 "$WORK/venv_siglip"
  uv pip install -p "$WORK/venv_siglip/bin/python" torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
  uv pip install -p "$WORK/venv_siglip/bin/python" transformers==4.51.3 sentencepiece protobuf pillow
fi

mkdir -p "$OUT"
for model in $MODELS; do
  for split in val test; do
    "$WORK/venv_siglip/bin/python" "$WORK/scripts/siglip_zeroshot.py" --model "$model" --split "$split" \
      --out "$OUT/$(basename "$model")_$split.json"
  done
done
