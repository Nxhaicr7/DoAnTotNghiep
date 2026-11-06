#!/usr/bin/env bash
# Chạy trên MÁY VAST (một lần cho mỗi máy thuê; Stop/Start máy thì không cần chạy lại).
# Cài môi trường IDM-VTON đúng phiên bản trong environment.yaml gốc và tải trọng số (~28 GB).
set -euo pipefail

WORK=${WORK:-/workspace}
cd "$WORK"

[ -d IDM-VTON ] || git clone --depth 1 https://github.com/yisol/IDM-VTON.git

# Python 3.10 riêng (uv), không phụ thuộc Python/PyTorch có sẵn của template
command -v uv >/dev/null || pip install -q uv
[ -d venv ] || uv venv -p 3.10 venv
source venv/bin/activate

# Giống environment.yaml: torch 2.0.1 + CUDA 11.8
uv pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
# huggingface_hub<0.26: diffusers 0.25.0 còn dùng hàm cached_download (bị xoá ở 0.26)
uv pip install accelerate==0.25.0 transformers==4.36.2 diffusers==0.25.0 "huggingface_hub[hf_transfer]<0.26" \
  einops==0.7.0 scipy==1.11.1 "numpy<2" opencv-python-headless safetensors tqdm \
  torchmetrics==1.2.1 lpips

# File caption đi kèm repo, inference.py đọc ở <data_dir>/test/
mkdir -p "$WORK/VITON-HD/test"  # get_vitonhd.sh tải dữ liệu sau bước này
cp IDM-VTON/vitonhd_test_tagged.json "$WORK/VITON-HD/test/"

# Tải trước trọng số; bỏ densepose/humanparsing/openpose (chỉ cần cho ảnh người dùng thật)
HF_HUB_ENABLE_HF_TRANSFER=1 python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("yisol/IDM-VTON", ignore_patterns=["densepose/*", "humanparsing/*", "openpose/*"])
EOF

# torch 2.0.1 không chạy trên GPU đời mới (RTX 50xx, compute capability >= 10)
python -c "
import torch
cap = torch.cuda.get_device_capability(0)
print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0), '| sm', cap)
assert cap[0] < 10, 'GPU nay qua moi cho torch 2.0.1 - hay thue RTX 4090/3090/A6000/A100'
"
echo "Xong. Tiếp theo: bash $WORK/scripts/run_eval.sh   (mặc định chạy thử 10 mẫu)"
