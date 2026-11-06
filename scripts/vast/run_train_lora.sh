#!/usr/bin/env bash
# Chạy trên MÁY VAST, trong tmux, sau setup_env.sh và get_vitonhd.sh.
#   0. Tách 200 cặp train làm tập val (make_val_split.py); train trên 11.447 cặp còn lại.
#   1. Chạy thử (~8 phút): train 20 bước, chạy lại tới 30 bước (phải tự tiếp tục từ state.pt),
#      sinh 4 ảnh test với LoRA thử -> lỗi nào cũng lộ ra trước khi tốn nhiều giờ GPU.
#   2. Chấm tập val với model gốc (epoch 0), rồi train từng epoch (LoRA r8, batch 4) và chấm val sau mỗi
#      epoch (~13 phút/lần). Chọn epoch có LPIPS val thấp nhất (FID/KID không đáng tin với 200 ảnh).
#   3. Chấm epoch được chọn trên N_EVAL ảnh test (mặc định đủ 2.032) — cùng cấu hình baseline
#      (1024x768, 30 bước, seed 42, guidance 2.0) để so trực tiếp. Tập test chỉ dùng ở bước này.
# Máy bị ngắt: chạy lại với SKIP_SMOKE=1 — train tự tiếp tục từ state.pt, val đã chấm thì bỏ qua.
set -euo pipefail

WORK=${WORK:-/workspace}
EPOCHS=${EPOCHS:-3}
N_EVAL=${N_EVAL:-all}
TRAIN_DATA=$WORK/VITON-HD-trainsplit
VAL_DATA=$WORK/VITON-HD-val
OUT=$WORK/lora
VAL_RES=$WORK/results/val
source "$WORK/venv/bin/activate"
uv pip install -q peft==0.10.0 "setuptools<70"
cd "$WORK/IDM-VTON"

python "$WORK/scripts/make_val_split.py" --data "$WORK/VITON-HD" --train_root "$TRAIN_DATA" --val_root "$VAL_DATA"

train() {  # train <out_dir> <tham số thêm...>
  local out=$1; shift
  mkdir -p "$out"
  python "$WORK/scripts/train_lora.py" --data_dir "$TRAIN_DATA" --out_dir "$out" "$@" 2>&1 | tee -a "$out/train.log"
}

val_eval() {  # val_eval <epoch> -> $VAL_RES/epoch<N>/metrics.json (epoch 0 = model gốc)
  local dir=$VAL_RES/epoch$1
  [ -f "$dir/metrics.json" ] && return 0
  local lora=""
  [ "$1" -gt 0 ] && lora=$OUT/lora_epoch$1.safetensors
  DATA=$VAL_DATA N=all BATCH=2 LORA=$lora OUT_DIR=$dir bash "$WORK/scripts/run_eval.sh"
}

if [ -z "${SKIP_SMOKE:-}" ]; then
  SMOKE=$WORK/lora_smoke
  rm -rf "$SMOKE"
  train "$SMOKE" --max_steps 20 --save_every 10 --log_every 10
  train "$SMOKE" --max_steps 30 --save_every 10 --log_every 10
  grep -q "Tiếp tục từ" "$SMOKE/train.log" || { echo ">>> Không tự tiếp tục được từ state.pt"; exit 1; }
  N=4 BATCH=2 LORA=$SMOKE/lora_last.safetensors OUT_DIR=$WORK/results/smoke bash "$WORK/scripts/run_eval.sh"
  echo ">>> Chạy thử OK"
fi

val_eval 0
for e in $(seq 1 "$EPOCHS"); do
  train "$OUT" --epochs "$e"
  val_eval "$e"
done

# Bảng kết quả val + chọn epoch (chỉ trong các epoch LoRA; ghi rõ có thắng model gốc hay không)
BEST=$(python - "$VAL_RES" "$EPOCHS" <<'EOF'
import json, sys
root, epochs = sys.argv[1], int(sys.argv[2])
rows = {e: json.load(open(f"{root}/epoch{e}/metrics.json")) for e in range(epochs + 1)}
best = min(range(1, epochs + 1), key=lambda e: rows[e]["lpips_mean"])
summary = {"criterion": "lpips_mean (thấp hơn tốt hơn)", "best_epoch": best,
           "lora_beats_base_on_val": rows[best]["lpips_mean"] < rows[0]["lpips_mean"],
           "per_epoch": {e: {k: r[k] for k in ("ssim_mean", "lpips_mean")} for e, r in rows.items()}}
json.dump(summary, open(f"{root}/summary.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(summary, indent=2, ensure_ascii=False), file=sys.stderr)
print(best)
EOF
)
echo ">>> Epoch được chọn theo val: $BEST"
[ -f "$WORK/results/lora_lora_epoch${BEST}_paired_n$N_EVAL/metrics.json" ] ||
  N=$N_EVAL LORA=$OUT/lora_epoch$BEST.safetensors bash "$WORK/scripts/run_eval.sh"
echo "Xong. LoRA: $OUT | val: $VAL_RES/summary.json | test: $WORK/results/lora_lora_epoch${BEST}_paired_n$N_EVAL"
