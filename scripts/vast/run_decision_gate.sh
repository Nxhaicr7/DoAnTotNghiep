#!/usr/bin/env bash
# Chạy trên MÁY VAST (máy đã có venv + trọng số IDM-VTON từ setup_env.sh), nên chạy trong tmux.
#   1. Đo lặp suy luận (torch.cuda): batch 1 và 2, 3 lần lặp x 8 ảnh.
#   2. Đo chi phí fine-tune: up-block, LoRA r8, full — vài batch size, mỗi cấu hình 20 bước sau 3 bước warmup.
# Một cấu hình hết VRAM (OOM) vẫn ghi kết quả {"oom": true} và chạy tiếp cấu hình sau.
set -uo pipefail

WORK=${WORK:-/workspace}
OUT=$WORK/results/decision_gate
TRAIN=$WORK/VITON-HD_train_subset
PRICE=${PRICE:-2.7}
mkdir -p "$OUT"
source "$WORK/venv/bin/activate"

# Thư viện cho LoRA và Adam 8-bit (tương thích torch 2.0.1 + CUDA 11.8).
# setuptools: triton (bitsandbytes import) cần, venv của uv không có sẵn.
# nvidia-cusparse-cu11: bitsandbytes cần libcusparse.so.11, wheel torch 2.0.1 cu118 không kèm.
uv pip install -q peft==0.10.0 bitsandbytes==0.43.1 "setuptools<70" nvidia-cusparse-cu11
export LD_LIBRARY_PATH=$(python -c "import nvidia.cusparse, os; print(os.path.join(nvidia.cusparse.__path__[0], 'lib'))"):${LD_LIBRARY_PATH:-}
cp "$WORK/IDM-VTON/vitonhd_train_tagged.json" "$TRAIN/train/"
cd "$WORK/IDM-VTON"

[ -n "${SKIP_INFER:-}" ] || for b in 1 2; do
  python "$WORK/scripts/measure_inference.py" --data_dir "$WORK/VITON-HD" --batch $b \
    --out "$OUT/inference_b$b.json" 2>&1 | tail -n 25
done

probe() {  # probe <tên> <tham số...>
  local name=$1; shift
  python "$WORK/scripts/ft_probe.py" --data_dir "$TRAIN" --price_per_hour "$PRICE" \
    --out "$OUT/$name.json" "$@" 2>&1 | tail -n 30
}
probe upblock_b1 --mode upblock --batch 1
probe upblock_b2 --mode upblock --batch 2
probe upblock_b4 --mode upblock --batch 4
probe lora8_b1   --mode lora --lora_rank 8 --batch 1
probe lora8_b2   --mode lora --lora_rank 8 --batch 2
probe lora8_b4   --mode lora --lora_rank 8 --batch 4
probe full_b1_8bit --mode full --batch 1 --optim adamw8bit
probe full_b2_8bit --mode full --batch 2 --optim adamw8bit

uv pip freeze > "$OUT/pip_freeze.txt"
nvidia-smi --query-gpu=name,driver_version --format=csv > "$OUT/gpu.txt"
echo "Xong. Kết quả: $OUT"
