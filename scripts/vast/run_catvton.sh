#!/usr/bin/env bash
# Chạy trên MÁY VAST, sau setup_catvton.sh. CatVTON (paired) trên N mẫu test + metric bằng
# CÙNG compute_metrics.py với IDM-VTON.
#   bash run_catvton.sh                          -> 10 mẫu, checkpoint vitonhd, 512x384
#   N=all CKPT=vitonhd bash run_catvton.sh       -> cấu hình chính thức cho VITON-HD (512x384)
#   N=all CKPT=mix bash run_catvton.sh           -> checkpoint 1024, cùng độ phân giải IDM-VTON
# Thông số mặc định của tác giả: 50 steps, guidance 2.5, seed 555, bf16, batch 8. Không --repaint.
set -euo pipefail

WORK=${WORK:-/workspace}
N=${N:-10}
CKPT=${CKPT:-vitonhd}
BATCH=${BATCH:-8}
if [ "$CKPT" = "mix" ]; then W=768; H=1024; else W=384; H=512; fi
DATA=$WORK/catvton_data
OUT=$WORK/results/catvton_${CKPT}_paired_n$N
source "$WORK/venv_catvton/bin/activate"
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

if [ "$N" = "all" ]; then
  RUN_DATA=$DATA
else
  RUN_DATA=$WORK/catvton_subset_n$N
  mkdir -p "$RUN_DATA"
  ln -sfn "$WORK/VITON-HD/test" "$RUN_DATA/test"
  head -n "$N" "$DATA/test_pairs_unpaired.txt" > "$RUN_DATA/test_pairs_unpaired.txt"
fi

rm -rf "$OUT"; mkdir -p "$OUT"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$OUT/vram_log.txt" &
date +%s > "$OUT/start_time.txt"
(cd "$WORK/CatVTON" && CATVTON_CKPT=$CKPT python "$WORK/scripts/catvton_infer.py" \
    --dataset_name vitonhd --data_root_path "$RUN_DATA" --output_dir "$OUT/raw" \
    --width $W --height $H --num_inference_steps 50 --guidance_scale 2.5 --seed 555 \
    --mixed_precision bf16 --batch_size "$BATCH" --dataloader_num_workers 8 --eval_pair) \
  2>&1 | tee "$OUT/inference.log"
ln -sfn "$OUT/raw/vitonhd-$H/paired" "$OUT/images"

{
  echo "model=CatVTON ckpt=$CKPT n_samples=$N batch=$BATCH size=${W}x${H}"
  echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
  echo "catvton_commit=$(git -C "$WORK/CatVTON" rev-parse HEAD)"
  echo "args=--num_inference_steps 50 --guidance_scale 2.5 --seed 555 --mixed_precision bf16 (paired, no repaint)"
  uv pip freeze
} > "$OUT/run_config.txt"

# Dùng python của venv IDM-VTON (có lpips/torchmetrics) -> cùng một code metric cho cả hai model
"$WORK/venv/bin/python" "$WORK/scripts/compute_metrics.py" --pred_dir "$OUT/images/" --gt_dir "$WORK/VITON-HD/test/image" \
  --start_time "$(cat "$OUT/start_time.txt")" --vram_log "$OUT/vram_log.txt" --batch "$BATCH" \
  --out "$OUT/metrics.json"
