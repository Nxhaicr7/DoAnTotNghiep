#!/usr/bin/env bash
# Chạy trên MÁY VAST, SAU setup_env.sh (IDM-VTON) và setup_catvton.sh (CatVTON).
# Bổ sung những gì thí nghiệm so sánh 3 model cần:
#   1. IDM-VTON: trọng số tiền xử lý của demo (DensePose, human parsing, OpenPose) + thư viện cho detectron2 kèm repo
#   2. CatVTON: thư viện cho AutoMasker (DensePose + SCHP)
#   3. FastFit: repo + venv riêng + trọng số FastFit-SR-1024 và Human-Toolkit (DWPose, DensePose, SCHP)
# Cuối cùng thử import ở cả 3 venv để lỗi thiếu thư viện lộ ra NGAY, trước khi tốn giờ GPU.
set -euo pipefail

WORK=${WORK:-/workspace}
cd "$WORK"
export HF_HUB_ENABLE_HF_TRANSFER=1

# 1. IDM-VTON — file trong IDM-VTON/ckpt của git chỉ là con trỏ LFS (vài chục byte) → thay bằng file thật trên HF
source venv/bin/activate
uv pip install onnxruntime==1.16.3 fvcore iopath cloudpickle omegaconf pycocotools termcolor tabulate pyyaml av \
  matplotlib scikit-image
rm -f IDM-VTON/ckpt/densepose/model_final_162be9.pkl IDM-VTON/ckpt/humanparsing/parsing_*.onnx \
  IDM-VTON/ckpt/openpose/ckpts/body_pose_model.pth
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("yisol/IDM-VTON", local_dir="IDM-VTON/ckpt", local_dir_use_symlinks=False,
                  allow_patterns=["densepose/*", "humanparsing/*", "openpose/*"])
EOF
deactivate

# 2. CatVTON — AutoMasker cần detectron2/densepose kèm repo, các thư viện dưới đây
source venv_catvton/bin/activate
uv pip install fvcore iopath cloudpickle omegaconf pycocotools av scikit-image opencv-python-headless matplotlib \
  termcolor tabulate pyyaml
deactivate

# 3. FastFit — requirements.txt gốc không ghim phiên bản; ghim torch giống CatVTON (driver CUDA 12.x)
[ -d FastFit ] || git clone --depth 1 https://github.com/Zheng-Chong/FastFit.git
[ -d venv_fastfit ] || uv venv -p 3.10 venv_fastfit
source venv_fastfit/bin/activate
uv pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
uv pip install diffusers==0.33.1 transformers==4.46.3 accelerate==1.1.1 "huggingface_hub[hf_transfer]" \
  "numpy<2" opencv-python-headless scikit-image fvcore iopath cloudpickle pycocotools av onnxruntime omegaconf \
  einops safetensors tqdm matplotlib termcolor tabulate pyyaml prettytable
uv pip install easy-dwpose --no-deps  # theo README (tránh xung đột phiên bản)
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("zhengchong/FastFit-SR-1024", local_dir="FastFit/Models/FastFit-SR-1024")
snapshot_download("zhengchong/Human-Toolkit", local_dir="FastFit/Models/Human-Toolkit")
EOF
deactivate

# 4. Kiểm tra import (không chạy model)
echo ">>> Kiểm tra import"
(cd IDM-VTON && "$WORK/venv/bin/python" -c "
import sys; sys.path[:0] = ['.', 'gradio_demo']
import apply_net, utils_mask
from preprocess.humanparsing.run_parsing import Parsing
from preprocess.openpose.run_openpose import OpenPose
print('IDM-VTON OK')")
(cd CatVTON && "$WORK/venv_catvton/bin/python" -c "
from model.cloth_masker import AutoMasker; from model.pipeline import CatVTONPipeline; print('CatVTON OK')")
(cd FastFit && "$WORK/venv_fastfit/bin/python" -c "
from module.pipeline_fastfit import FastFitPipeline
from parse_utils import DWposeDetector, DensePose, SCHP, cloth_agnostic_mask; print('FastFit OK')")
ls -la IDM-VTON/ckpt/densepose IDM-VTON/ckpt/humanparsing IDM-VTON/ckpt/openpose/ckpts
echo "Xong. Tiếp theo: SMOKE=1 bash $WORK/scripts/run_compare.sh"
