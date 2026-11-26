#!/bin/bash
# Fine-tune DeCo-VTON trên máy Vast (GPU ≥ 40 GB, VD A6000/L40S/A100/H100; KHÔNG RTX 50xx nếu torch không hỗ trợ).
# Ở máy local (gốc repo): python3 scripts/train/select_balanced.py train_data/deco512   (tạo index_train.jsonl), rồi đẩy code + dữ liệu đã chuẩn bị (prep_deco_data.py, ~1 GB):
#   rsync -avz -e "ssh -p <PORT>" scripts/train ai-services/tryon-service/shape_mask.py scripts/vast/train_deco.sh root@<IP>:/workspace/code/
#   rsync -avz -e "ssh -p <PORT>" train_data/deco512 root@<IP>:/workspace/data/
# Trên máy Vast:  tmux new -s ft 'bash /workspace/code/train_deco.sh 2>&1 | tee /workspace/ft.log'
# Biến: STEPS (mặc định 2000), BS (16), ACCUM (2), SMOKE=1 (20 bước thử trước), RUN (tên thư mục runs/, mặc định ft1),
#       EXTRA (thêm tham số, VD "--aug_p 0"), DATA (các thư mục dữ liệu, mặc định data/deco512; ft3: "data/deco512 data/dc512" = trộn ~25% DressCode). ft2 + ablation (21/10):  BS=32 ACCUM=1 RUN=ft2 ...; rồi SMOKE=0 BS=32 ACCUM=1 RUN=ft2_aug0 EXTRA="--aug_p 0" ...
set -e
cd /workspace
STEPS=${STEPS:-2000}; BS=${BS:-16}; ACCUM=${ACCUM:-2}
if [ ! -d venv ]; then
  pip install -q uv
  uv venv venv --python 3.12
  uv pip install --python venv/bin/python torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python venv/bin/python diffusers==0.35.1 transformers==4.46.3 accelerate safetensors opencv-python-headless pillow numpy
  git clone -q https://github.com/Levinna/DeCo-VTON.git
  uv pip install --python venv/bin/python --no-deps -e DeCo-VTON
fi
# train_deco.py tìm shape_mask.py ở ../../ai-services/tryon-service so với chính nó → dựng đúng cấu trúc thư mục
mkdir -p repo/scripts repo/ai-services/tryon-service
cp -r code/train repo/scripts/ && cp code/shape_mask.py repo/ai-services/tryon-service/
PY=venv/bin/python
if [ "${SMOKE:-1}" = "1" ]; then
  $PY repo/scripts/train/train_deco.py --data ${DATA:-data/deco512} --out runs/smoke --steps 20 --bs $BS --accum 1 --save_every 100000
fi
$PY repo/scripts/train/train_deco.py --data ${DATA:-data/deco512} --out runs/${RUN:-ft1} --steps $STEPS --bs $BS --accum $ACCUM $EXTRA
echo FT_DONE
