#!/usr/bin/env bash
# Chạy trên MÁY VAST. Cài CatVTON vào venv riêng (không đụng venv của IDM-VTON) và tải trọng số.
# Không dùng GPU -> chạy song song với baseline IDM-VTON được.
set -euo pipefail

WORK=${WORK:-/workspace}
cd "$WORK"

[ -d CatVTON ] || git clone --depth 1 https://github.com/Zheng-Chong/CatVTON.git
[ -d venv_catvton ] || uv venv -p 3.9 venv_catvton
source venv_catvton/bin/activate

# Theo requirements.txt của CatVTON; diffusers ghim bản phát hành thay vì git main để tái lập được
uv pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
uv pip install accelerate==0.31.0 diffusers==0.31.0 transformers==4.46.3 "huggingface_hub[hf_transfer]<0.27" \
  numpy==1.26.4 pillow==10.3.0 scipy==1.13.1 tqdm packaging safetensors

# CatVTON đọc <data_root>/test_pairs_unpaired.txt và <data_root>/test/{image,cloth,agnostic-mask}
mkdir -p "$WORK/catvton_data"
ln -sfn "$WORK/VITON-HD/test" "$WORK/catvton_data/test"
if [ -f "$WORK/VITON-HD/test_pairs.txt" ]; then  # máy chỉ chạy so sánh 3 model thì không có VITON-HD
  cp "$WORK/VITON-HD/test_pairs.txt" "$WORK/catvton_data/test_pairs_unpaired.txt"
fi

# Tải trước: base SD1.5 inpainting (chỉ scheduler + unet; inference chạy skip_safety_check),
# VAE sd-vae-ft-mse, trọng số attention CatVTON
HF_HUB_ENABLE_HF_TRANSFER=1 python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("booksforcharlie/stable-diffusion-inpainting",
                  allow_patterns=["scheduler/*", "unet/*", "model_index.json"])
snapshot_download("stabilityai/sd-vae-ft-mse", ignore_patterns=["*.bin"])
snapshot_download("zhengchong/CatVTON")
EOF
echo "Xong. Tiếp theo: bash $WORK/scripts/run_catvton.sh"
