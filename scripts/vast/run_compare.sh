#!/usr/bin/env bash
# Chạy trên MÁY VAST, trong tmux, sau setup_compare.sh. So sánh IDM-VTON / CatVTON-mix / FastFit-SR:
#   A. DressCode test PAIRED (compare_data/dc): mỗi model dùng script + tiền xử lý chính thức của tác giả,
#      chấm SSIM/LPIPS bằng CÙNG compute_metrics.py (FID/KID tính sau ở máy local bằng compute_fid.py).
#   B. Ảnh đời thường (compare_data/wild): mỗi model tự tạo mask như demo → để chấm mù ở local.
#   SMOKE=1 bash run_compare.sh   -> mỗi model 2 cặp DC/loại + 3 ảnh wild, để bắt lỗi trước (~10 phút)
#   bash run_compare.sh           -> chạy đủ; chạy lại thì bỏ qua ảnh đã sinh
#   Mặc định 3 model chạy song song (cần GPU ≥ 48 GB; H100/A100 80 GB tốt nhất); PARALLEL=0 để chạy lần lượt.
# Thông số = mặc định của tác giả: IDM 30 bước/guidance 2.0/seed 42; CatVTON 50/2.5 (seed 555 khi đánh giá DC,
# 42 ở demo); FastFit 50/2.5/seed 42. Cả 3 sinh ảnh 1024×768.
set -uo pipefail  # không dùng -e: một model lỗi thì 2 model kia vẫn chạy và vẫn tính metric

WORK=${WORK:-/workspace}
DATA=$WORK/compare_data
OUT=$WORK/results/compare${SMOKE:+_smoke}
LIMIT=()
if [ -n "${SMOKE:-}" ]; then LIMIT=(--limit 3); fi
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Tập DC dùng cho lượt chạy: SMOKE -> 2 cặp/loại (cắt file pairs, dùng chung thư mục ảnh)
DC=$DATA/dc
if [ -n "${SMOKE:-}" ]; then
  DC=$WORK/compare_smoke/dc
  rm -rf "$DC"; mkdir -p "$DC/fastfit"
  for tool in idm catvton; do
    for cat in upper_body lower_body dresses; do
      mkdir -p "$DC/$tool/$cat"
      for sub in "$DATA/dc/$tool/$cat"/*/; do ln -sfn "$sub" "$DC/$tool/$cat/$(basename "$sub")"; done
      [ -f "$DATA/dc/$tool/$cat/dc_caption.txt" ] && cp "$DATA/dc/$tool/$cat/dc_caption.txt" "$DC/$tool/$cat/"
      head -n 2 "$DATA/dc/$tool/$cat/test_pairs_paired.txt" > "$DC/$tool/$cat/test_pairs_paired.txt"
    done
  done
  for sub in person cloth mask dwpose; do ln -sfn "$DATA/dc/fastfit/$sub" "$DC/fastfit/$sub"; done
  for c in upper lower dresses; do grep " $c\$" "$DATA/dc/fastfit/test_pairs_unpaired.txt" | head -n 2; done \
    > "$DC/fastfit/test_pairs_unpaired.txt"
fi

# Mỗi model: phần A (DressCode) rồi phần B (ảnh đời thường). Ba model chạy SONG SONG trên cùng một GPU
# (VRAM cộng lại ~20 + 8 + 7 GB < 80 GB của H100/A100) để rút ngắn thời gian; PARALLEL=0 để chạy lần lượt.
run_idm() {
  for cat in upper_body lower_body dresses; do
    (cd "$WORK/IDM-VTON" && "$WORK/venv/bin/accelerate" launch --num_processes 1 --num_machines 1 \
        --mixed_precision no --dynamo_backend no inference_dc.py \
        --width 768 --height 1024 --num_inference_steps 30 --output_dir "$OUT/dc/idm/$cat" \
        --data_dir "$DC/idm" --seed 42 --test_batch_size 2 --guidance_scale 2.0 --category "$cat")
  done
  "$WORK/venv/bin/python" "$WORK/scripts/wild_idm.py" --data "$DATA/wild" --out "$OUT/wild/idm" "${LIMIT[@]}"
}

run_catvton() {  # inference.py gốc qua catvton_infer.py để chọn checkpoint mix (1024)
  (cd "$WORK/CatVTON" && CATVTON_CKPT=mix "$WORK/venv_catvton/bin/python" "$WORK/scripts/catvton_infer.py" \
      --dataset_name dresscode --data_root_path "$DC/catvton" --output_dir "$OUT/dc/catvton_raw" \
      --width 768 --height 1024 --num_inference_steps 50 --guidance_scale 2.5 --seed 555 \
      --mixed_precision bf16 --batch_size 8 --dataloader_num_workers 8 --eval_pair)
  mkdir -p "$OUT/dc/catvton"
  for cat in upper_body lower_body dresses; do
    ln -sfn "$OUT/dc/catvton_raw/dresscode-1024/paired/$cat" "$OUT/dc/catvton/$cat"
  done
  "$WORK/venv_catvton/bin/python" "$WORK/scripts/wild_catvton.py" --data "$DATA/wild" --out "$OUT/wild/catvton" \
    "${LIMIT[@]}"
}

run_fastfit() {  # dc_fastfit.py: dữ liệu như infer_datasets.py gốc (bản gốc lỗi với tensor, xem đầu file)
  "$WORK/venv_fastfit/bin/python" "$WORK/scripts/dc_fastfit.py" --data "$DC/fastfit" --out "$OUT/dc/fastfit_raw"
  for cat in upper_body lower_body dresses; do  # lưu chung một thư mục -> tách theo loại đồ bằng symlink
    mkdir -p "$OUT/dc/fastfit/$cat"
    while read -r person _; do
      f=$OUT/dc/fastfit_raw/$person
      if [ -f "$f" ]; then ln -sfn "$f" "$OUT/dc/fastfit/$cat/$person"; fi
    done < "$DC/idm/$cat/test_pairs_paired.txt"
  done
  "$WORK/venv_fastfit/bin/python" "$WORK/scripts/wild_fastfit.py" --data "$DATA/wild" --out "$OUT/wild/fastfit" \
    "${LIMIT[@]}"
}

declare -A PIDS STATUS
for model in idm catvton fastfit; do
  echo ">>> Bắt đầu $model (log: $OUT/$model.log)"
  if [ "${PARALLEL:-1}" = "1" ]; then
    ( "run_$model" ) > "$OUT/$model.log" 2>&1 &
    PIDS[$model]=$!
  else
    if ( "run_$model" ) > "$OUT/$model.log" 2>&1; then STATUS[$model]=OK; else STATUS[$model]=LỖI; fi
  fi
done
for model in "${!PIDS[@]}"; do
  if wait "${PIDS[$model]}"; then STATUS[$model]=OK; else STATUS[$model]=LỖI; fi
done
for model in idm catvton fastfit; do
  echo ">>> $model: ${STATUS[$model]}  (đuôi log:)"; tail -n 3 "$OUT/$model.log"
done

echo ">>> [A] SSIM / LPIPS (cùng một code cho cả 3 model)"
for model in idm catvton fastfit; do
  for cat in upper_body lower_body dresses; do
    if ls "$OUT/dc/$model/$cat/"*.jpg > /dev/null 2>&1; then
      "$WORK/venv/bin/python" "$WORK/scripts/compute_metrics.py" --pred_dir "$OUT/dc/$model/$cat" \
        --gt_dir "$DATA/dc/gt" --size 768 1024 --out "$OUT/dc/metrics_${model}_${cat}.json" > /dev/null
    fi
  done
done
"$WORK/venv/bin/python" - "$OUT/dc" <<'EOF'
import json, sys, glob, os
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "metrics_*.json"))):
    m = json.load(open(f)); name = os.path.basename(f)[8:-5]
    rows.append(f"{name:28s} n={m['n_images']:4d}  SSIM={m['ssim_mean']:.4f}  LPIPS={m['lpips_mean']:.4f}")
print("\n".join(rows))
EOF

echo ">>> [B] Ảnh đời thường: số ảnh OK / lỗi tiền xử lý / tốc độ"
for model in idm catvton fastfit; do
  [ -f "$OUT/wild/$model/log.jsonl" ] || { echo "$model wild: không có log"; continue; }
  "$WORK/venv/bin/python" - "$OUT/wild/$model/log.jsonl" "$model" <<'EOF'
import json, sys, statistics
r = [json.loads(l) for l in open(sys.argv[1])]
ok = [x["sec"] for x in r if "error" not in x]
print(f"{sys.argv[2]:8s} wild: {len(ok)}/{len(r)} ảnh OK, lỗi {len(r) - len(ok)}, "
      f"trung vị {statistics.median(ok) if ok else 0:.1f} s/ảnh (gồm tiền xử lý)")
EOF
done
echo ">>> Xong. Tải về máy local: rsync -avP -e 'ssh -p PORT' root@HOST:$OUT results/"
