#!/usr/bin/env bash
# Chạy trên MÁY VAST, sau setup_env.sh.
# Chạy IDM-VTON pretrained (paired) trên N mẫu test, đo VRAM đỉnh, thời gian/ảnh, SSIM/LPIPS.
#   bash run_eval.sh            -> chạy thử 10 mẫu
#   N=all bash run_eval.sh      -> baseline đầy đủ 2.032 mẫu
#   LORA=/workspace/lora/lora_last.safetensors N=all bash run_eval.sh -> cùng cấu hình, TryonNet gộp LoRA
#   DATA=<thư mục khác, VD tập val> OUT_DIR=<nơi lưu> bash run_eval.sh -> chấm trên tập khác
# Thông số giữ đúng inference.sh gốc: 1024x768, 30 steps, seed 42, guidance 2.0, batch 2.
set -euo pipefail

WORK=${WORK:-/workspace}
N=${N:-10}
BATCH=${BATCH:-2}
DATA=${DATA:-$WORK/VITON-HD}
OUT=$WORK/results/paired_n$N
SCRIPT=inference.py
if [ -n "${LORA:-}" ]; then
  OUT=$WORK/results/lora_$(basename "$LORA" .safetensors)_paired_n$N
  SCRIPT=$WORK/scripts/idm_infer_lora.py
  export LORA_PATH=$LORA
fi
OUT=${OUT_DIR:-$OUT}
source "$WORK/venv/bin/activate"
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

# Tập con N mẫu: symlink thư mục test, chỉ cắt file pairs
if [ "$N" = "all" ]; then
  RUN_DATA=$DATA
else
  RUN_DATA=$WORK/subset_n$N
  mkdir -p "$RUN_DATA"
  ln -sfn "$DATA/test" "$RUN_DATA/test"
  head -n "$N" "$DATA/test_pairs.txt" > "$RUN_DATA/test_pairs.txt"
fi

run_inference() {
  rm -rf "$OUT"; mkdir -p "$OUT/images"
  # Ghi VRAM đang dùng mỗi 0,5 s (tính cả CUDA context, đúng mức VRAM máy phải có)
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$OUT/vram_log.txt" &
  local mon=$!
  date +%s > "$OUT/start_time.txt"
  (cd "$WORK/IDM-VTON" && accelerate launch --num_processes 1 --num_machines 1 \
      --mixed_precision no --dynamo_backend no "$SCRIPT" \
      --width 768 --height 1024 --num_inference_steps 30 \
      --output_dir "$OUT/images" --data_dir "$RUN_DATA" \
      --seed 42 --test_batch_size "$1" --guidance_scale 2.0) 2>&1 | tee "$OUT/inference.log"
  local status=${PIPESTATUS[0]}
  kill $mon
  return "$status"
}

if ! run_inference "$BATCH"; then
  if grep -qi "out of memory" "$OUT/inference.log" && [ "$BATCH" -gt 1 ]; then
    echo ">>> Hết VRAM với batch $BATCH, chạy lại với batch 1"
    BATCH=1
    run_inference 1
  else
    echo ">>> Inference lỗi, xem $OUT/inference.log"; exit 1
  fi
fi

# Ghi lại cấu hình để tái lập thí nghiệm
{
  echo "n_samples=$N"; echo "batch=$BATCH"; echo "lora=${LORA:-none}"
  echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
  echo "idm_vton_commit=$(git -C "$WORK/IDM-VTON" rev-parse HEAD)"
  echo "args=--width 768 --height 1024 --num_inference_steps 30 --seed 42 --guidance_scale 2.0 (paired)"
  uv pip freeze
} > "$OUT/run_config.txt"

python "$WORK/scripts/compute_metrics.py" --pred_dir "$OUT/images" --gt_dir "$DATA/test/image" \
  --start_time "$(cat "$OUT/start_time.txt")" --vram_log "$OUT/vram_log.txt" --batch "$BATCH" \
  --out "$OUT/metrics.json"
