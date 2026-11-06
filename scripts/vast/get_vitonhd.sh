#!/usr/bin/env bash
# Chạy trên MÁY VAST, sau setup_env.sh. Tải VITON-HD (train + test) thẳng từ HuggingFace
# (zhengchong/VITON-HD, 5,3 GB, ~1–2 phút) thay vì upload từ máy nhà (push_data.sh: chậm, máy vẫn tính tiền).
# Đã kiểm chứng 2026-10-04: 4 thư mục cần dùng (image, cloth, image-densepose, agnostic-mask) của train + test
# và 2 file *_pairs.txt giống HỆT bản ở máy local (MD5 của 54.716 file). Ở đây kiểm tra SHA-256 của file tải về.
set -euo pipefail

WORK=${WORK:-/workspace}
SHA256=92033884ec48eaf743f638bdb420ca1c65e0ee8333f34bc3975f6b1b8a3588e6
TAR=$WORK/dl/zalando-hd-resized.tar.gz
source "$WORK/venv/bin/activate"

HF_HUB_ENABLE_HF_TRANSFER=1 python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('zhengchong/VITON-HD', 'zalando-hd-resized.tar.gz', repo_type='dataset', local_dir='$WORK/dl')"
echo "$SHA256  $TAR" | sha256sum -c -

# Chỉ giải nén phần IDM-VTON dùng (~4 GB thay vì cả bộ)
mkdir -p "$WORK/VITON-HD"
tar -xzf "$TAR" -C "$WORK/VITON-HD" --strip-components=1 --wildcards 'zalando-hd-resized/*_pairs.txt' \
  'zalando-hd-resized/*/image/*' 'zalando-hd-resized/*/cloth/*' \
  'zalando-hd-resized/*/image-densepose/*' 'zalando-hd-resized/*/agnostic-mask/*'
rm -rf "$WORK/dl"

# File caption đi kèm repo IDM-VTON; VitonHDDataset đọc ở <data_dir>/<phase>/
cp "$WORK/IDM-VTON/vitonhd_train_tagged.json" "$WORK/VITON-HD/train/"
cp "$WORK/IDM-VTON/vitonhd_test_tagged.json" "$WORK/VITON-HD/test/"
python "$WORK/scripts/check_dataset.py" --root "$WORK/VITON-HD" --captions_dir "$WORK/IDM-VTON"
echo "Xong. Tiếp theo (trong tmux): bash $WORK/scripts/run_train_lora.sh"
