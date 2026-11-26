# Báo cáo Baseline Virtual Try-On: IDM-VTON và CatVTON trên VITON-HD

_Ngày chạy: 28/09/2026 · Máy: Vast.ai, 1× NVIDIA H100 80GB SXM · Kết quả: thư mục `results/`_

---

## 1. Tóm tắt

| Model | Độ phân giải đánh giá | SSIM ↑ | LPIPS ↓ | FID ↓ | KID×1000 ↓ | Giây/ảnh | VRAM |
|---|---|---|---|---|---|---|---|
| **IDM-VTON** (pretrained) | 1024×768 | **0,8631** ± 0,063 | **0,1017** ± 0,036 | **6,11** | **1,11** | 7,55* | 25,6 GB |
| **IDM-VTON** (pretrained) | 512×384 | **0,8697** ± 0,064 | **0,0820** ± 0,033 | **6,21** | **1,16** | — | — |
| CatVTON (checkpoint VITON-HD) | 512×384 | 0,8289 ± 0,064 | 0,1122 ± 0,036 | 11,51 | 7,17 | 1,51* | 7,7 GB |

↑ = càng cao càng tốt, ↓ = càng thấp càng tốt, ± = độ lệch chuẩn trên 2.032 ảnh.
\* GPU bị quá nhiệt (thermal throttling) trong lúc chạy, nên thời gian chậm hơn bình thường
(IDM-VTON ~5 s/ảnh khi GPU không bị throttle, đo ở lần chạy thử 10 mẫu).

**Kết luận chính:**

1. Trên đủ **2.032 cặp test** của VITON-HD, so ở **cùng độ phân giải 512×384 và cùng code tính metric**,
   IDM-VTON tốt hơn CatVTON ở **98,4% số ảnh theo SSIM** và **96,0% số ảnh theo LPIPS**
   (LPIPS trung bình thấp hơn 0,030). Ở mức cả tập ảnh, **FID của IDM-VTON thấp gần một nửa**
   (6,21 so với 11,51) và **KID thấp khoảng 6 lần** (1,16 so với 7,17): ảnh IDM-VTON sinh ra
   "trông giống ảnh thật" hơn hẳn.
2. Nhìn bằng mắt, IDM-VTON giữ **họa tiết, texture vải, nhãn/logo nhỏ** tốt hơn rõ rệt (Hình 2).
   Điều này khớp với lý thuyết: IDM-VTON có GarmentNet đưa đặc trưng chi tiết của áo vào TryonNet.
3. Đổi lại, CatVTON **nhanh hơn (1,51 so với 7,55 giây/ảnh) và nhẹ hơn ~3 lần VRAM**. Đây là đánh đổi
   cần ghi rõ trong đồ án. Lưu ý tốc độ đo ở **hai độ phân giải khác nhau** (CatVTON 512×384, IDM-VTON
   1024×768 — gấp 4 lần số điểm ảnh) và GPU bị quá nhiệt, nên chưa phải so sánh tốc độ ngang hàng.
4. Đây là lý do có số liệu để trả lời câu hỏi **"vì sao chọn IDM-VTON"**: chất lượng tốt hơn trên
   gần như mọi ảnh test; ngoài ra IDM-VTON có code train chính thức, cần cho phần fine-tune.

---

## 2. Thiết lập thí nghiệm

### 2.1. Dữ liệu

- **VITON-HD test set**: 2.032 cặp (ảnh người + ảnh áo), ảnh gốc 1024×768.
- **Chế độ paired**: người mặc **đúng chiếc áo của chính họ**. Nhờ vậy ảnh gốc chính là đáp án đúng
  (ground truth) để so sánh. SSIM/LPIPS chỉ tính được ở chế độ này.
- Dùng **mask và DensePose có sẵn** của VITON-HD (`agnostic-mask/`, `image-densepose/`), chưa tự
  tính từ ảnh người dùng thật.

### 2.2. Metric

| Metric | Đo gì | Cài đặt |
|---|---|---|
| **SSIM** | Giống nhau về cấu trúc, độ sáng, độ tương phản (so theo từng vùng nhỏ) | `torchmetrics` 1.2.1, ảnh RGB [0,1] |
| **LPIPS** | Giống nhau theo cảm nhận thị giác (dùng feature của mạng AlexNet) | gói `lpips` 0.1.4, mạng `alex`, ảnh [-1,1] |
| Giây/ảnh | Tốc độ sinh ảnh (không tính lúc nạp model) | Tính từ thời điểm lưu các file ảnh |
| **FID** | Khoảng cách giữa **phân phối** ảnh sinh ra và **phân phối** ảnh thật, dựa trên đặc trưng 2.048 chiều của InceptionV3 | `clean-fid` (giống `eval.py` của CatVTON), mode `clean` |
| **KID** | Cùng ý tưởng FID nhưng dùng kernel, không bị chệch khi số ảnh ít; báo cáo ×1000 | `clean-fid` |
| VRAM đỉnh | Bộ nhớ GPU lớn nhất khi chạy | `nvidia-smi` ghi mỗi 0,5 giây |

**SSIM/LPIPS và FID/KID khác nhau thế nào:** SSIM/LPIPS so **từng cặp** (ảnh sinh ra với đúng ảnh gốc
của nó), trả lời "ảnh này có giống đáp án không". FID/KID so **hai tập ảnh**, trả lời "nhìn tổng thể,
ảnh sinh ra có giống ảnh thật không". Ví dụ: ảnh hơi mờ nhưng đúng vị trí vẫn có SSIM khá, nhưng FID sẽ
tệ vì InceptionV3 nhận ra ảnh mờ khác ảnh thật. FID/KID được tính ở chế độ **paired**; các bài báo
thường báo FID ở chế độ unpaired, nên không so trực tiếp với số trong bài báo được.

### 2.3. Các quyết định để so sánh công bằng

1. **Cùng dữ liệu, cùng cặp ảnh, cùng code metric** (`compute_metrics.py`) cho cả hai model. Không dùng
   script đánh giá riêng của từng repo, vì mỗi repo cài SSIM/LPIPS hơi khác nhau.
2. **Mỗi model chạy đúng thông số mặc định của tác giả** (lấy từ `inference.sh`/README gốc):
   - IDM-VTON: 30 bước khử nhiễu, guidance 2.0, seed 42, fp16, batch 2.
   - CatVTON: 50 bước khử nhiễu, guidance 2.5, seed 555, bf16, batch 8.
3. **Cùng độ phân giải khi so**: checkpoint VITON-HD của CatVTON (`vitonhd-16k-512`) được train ở
   512×384, nên CatVTON chạy ở 512×384; ảnh 1024×768 của IDM-VTON được **thu nhỏ về 512×384** trước
   khi tính metric (`--size 384 512`). Ảnh gốc cũng được thu nhỏ theo cùng cách (bicubic).
4. **Không dùng `--repaint` của CatVTON**: tùy chọn này dán lại nền của ảnh gốc lên ảnh sinh ra, làm
   SSIM đẹp hơn thực tế, trong khi IDM-VTON không có bước tương tự.
5. **Không sửa code gốc** của hai repo. Với CatVTON chỉ đổi tham số chọn checkpoint qua một file bọc
   ngoài (`catvton_infer.py`).

### 2.4. Môi trường (để tái lập)

| | IDM-VTON | CatVTON |
|---|---|---|
| Repo, commit | `yisol/IDM-VTON` @ `0d5f3ec` | `Zheng-Chong/CatVTON` @ `7818397` |
| Trọng số | `yisol/IDM-VTON` (HuggingFace) | `zhengchong/CatVTON` (`vitonhd-16k-512`) + `booksforcharlie/stable-diffusion-inpainting` + `stabilityai/sd-vae-ft-mse` |
| Python | 3.10 | 3.9 |
| torch | 2.0.1+cu118 | 2.4.0+cu121 |
| diffusers / transformers | 0.25.0 / 4.36.2 | 0.31.0 / 4.46.3 |
| Ghi chú | ghim `huggingface_hub<0.26` vì diffusers 0.25 còn dùng hàm `cached_download` | README gốc cài diffusers từ git main; ở đây ghim bản 0.31.0 để tái lập được |

Danh sách đầy đủ mọi thư viện nằm trong `results/*/run_config.txt`.

---

## 3. Cách chạy (từng bước)

> **Ghi chú (07/10/2026):** `push_data.sh` và `queue_compare.sh` đã được xoá khỏi `scripts/vast/` vì chỉ dùng một
> lần cho lượt chạy baseline này. Mã nguồn đầy đủ của hai file vẫn giữ trong mục 4 bên dưới để tái lập. Hiện nay,
> dữ liệu VITON-HD được tải thẳng trên máy GPU bằng `get_vitonhd.sh` thay cho `push_data.sh`.

### 3.1. Sơ đồ tổng thể

```
MÁY CỦA BẠN                          MÁY VAST (GPU)
───────────                          ──────────────
push_data.sh ── rsync ──────────►  /workspace/VITON-HD/test/{image, cloth, agnostic-mask, image-densepose}
                                    /workspace/VITON-HD/test_pairs.txt
                                    /workspace/scripts/*
                                        │
                     setup_env.sh ──────┤  venv/         (IDM-VTON: Python 3.10, torch 2.0.1) + trọng số ~28 GB
                  setup_catvton.sh ─────┤  venv_catvton/ (CatVTON:  Python 3.9,  torch 2.4.0)  + trọng số ~5 GB
                                        │
            run_eval.sh (IDM-VTON) ─────┤  → results/paired_n<N>/                → compute_metrics.py
      run_catvton.sh (CatVTON) ─────────┤  → results/catvton_<ckpt>_paired_n<N>/ → compute_metrics.py
                                        │
                  queue_compare.sh ─────┘  tự chạy CatVTON sau khi IDM-VTON xong
rsync ◄──── tải results/ về máy của bạn
```

### 3.2. Các lệnh cần gõ

**Trên máy của bạn** (PORT, IP lấy từ nút SSH trên trang Instances của Vast):

```bash
cd ~/Downloads/DoAnTotNghiep
bash scripts/vast/push_data.sh <PORT> <IP>        # đẩy ~610 MB dữ liệu test + script
ssh -p <PORT> root@<IP>
```

**Trên máy Vast:**

```bash
tmux new -s work                                   # mất kết nối thì máy vẫn chạy; vào lại: tmux attach -t work

# IDM-VTON
bash /workspace/scripts/setup_env.sh               # ~15–25 phút, chỉ chạy 1 lần
bash /workspace/scripts/run_eval.sh                # chạy thử 10 mẫu (~3 phút)
N=all bash /workspace/scripts/run_eval.sh          # baseline đủ 2.032 mẫu (~3–4,5 giờ trên H100)

# CatVTON
bash /workspace/scripts/setup_catvton.sh           # ~5 phút, chỉ chạy 1 lần
bash /workspace/scripts/run_catvton.sh             # chạy thử 10 mẫu
N=all CKPT=vitonhd bash /workspace/scripts/run_catvton.sh   # đủ 2.032 mẫu @512×384 (~1 giờ)
N=all CKPT=mix     bash /workspace/scripts/run_catvton.sh   # (chưa chạy) checkpoint 1024×768

# Metric IDM-VTON ở 512×384 để so với CatVTON
/workspace/venv/bin/python /workspace/scripts/compute_metrics.py \
  --pred_dir /workspace/results/paired_nall/images --gt_dir /workspace/VITON-HD/test/image \
  --size 384 512 --out /workspace/results/paired_nall/metrics_384x512.json
```

**Trên máy của bạn, khi xong:**

```bash
rsync -avP -e "ssh -p <PORT>" root@<IP>:/workspace/results/ ~/Downloads/DoAnTotNghiep/results/
```

Sau đó **Stop máy trên Vast** (GPU đứng không vẫn tính tiền).

### 3.3. Kết quả nằm ở đâu

Mỗi lần chạy tạo một thư mục trong `results/`:

| File | Nội dung |
|---|---|
| `images/` | Ảnh sinh ra, **cùng tên với ảnh gốc** trong `test/image/` |
| `metrics.json` | SSIM, LPIPS trung bình; giây/ảnh; VRAM đỉnh |
| `metrics_per_image.csv` | SSIM, LPIPS của **từng ảnh** (dùng cho phân tích lỗi) |
| `run_config.txt` | GPU, commit repo, tham số, toàn bộ phiên bản thư viện |
| `inference.log`, `vram_log.txt`, `start_time.txt` | Log để kiểm tra lại |

---

## 4. Giải thích code

### 4.1. IDM-VTON chạy như thế nào (`inference.py` gốc)

Đây chính là luồng 7 bước trong `IDM_VTON_LEARNING_GUIDE.md` (Bài 5), rút gọn từ code gốc:

```python
# (1) Đọc dữ liệu có sẵn của VITON-HD
mask = Image.open("test/agnostic-mask/xxx_mask.png")     # vùng áo cần vẽ lại
im_mask = image * (1 - mask)                              # ảnh agnostic: xoá vùng áo
pose_img = Image.open("test/image-densepose/xxx.jpg")     # DensePose: hình dạng cơ thể
caption = "model is wearing a " + tag                     # tag lấy từ vitonhd_test_tagged.json

# (2)-(7) Gọi pipeline
images = pipe(
    cloth=ảnh_áo,               # → GarmentNet (unet_encoder): giữ chi tiết họa tiết/logo
    ip_adapter_image=áo_CLIP,   # → IP-Adapter: "hiểu tổng thể" chiếc áo
    prompt_embeds=...,          # → 2 text encoder của SDXL
    pose_img=pose_img,          # → nối vào input của TryonNet
    mask_image=mask, image=ảnh_người,
    num_inference_steps=30,     # khử nhiễu 30 bước trong latent space
    guidance_scale=2.0,
)                               # VAE decoder → ảnh 1024×768, lưu cùng tên ảnh gốc
```

### 4.2. CatVTON khác IDM-VTON thế nào

- Dựa trên **Stable Diffusion 1.5 inpainting** (nhỏ hơn SDXL của IDM-VTON nhiều).
- **Không có GarmentNet, không có IP-Adapter, không có text**: ảnh người và ảnh áo được **ghép cạnh
  nhau** (concatenate) rồi đưa vào một UNet duy nhất; chỉ các lớp self-attention được train.
- Vì vậy nhẹ và nhanh hơn nhiều, nhưng ít "kênh" để mang chi tiết áo vào hơn, điều này khớp với kết
  quả: mất họa tiết nhỏ, texture và nhãn áo (Hình 2).

### 4.3. Metric được tính thế nào (`compute_metrics.py`)

1. Liệt kê ảnh trong thư mục kết quả, ghép với **ảnh gốc cùng tên** (paired).
2. Nếu có `--size W H`: đưa ảnh sinh ra về W×H; ảnh gốc luôn được đưa về đúng kích thước ảnh sinh ra.
3. SSIM trên ảnh [0,1]; LPIPS (AlexNet) trên ảnh [-1,1].
4. Giây/ảnh = (thời điểm lưu ảnh cuối − thời điểm lưu batch đầu) / số ảnh sau batch đầu, nên không
   tính thời gian nạp model.
5. Ghi `metrics.json` (trung bình) và `metrics_per_image.csv` (từng ảnh).

### 4.4. Mã nguồn đầy đủ

Tất cả nằm trong `scripts/vast/`. Code dưới đây được chèn tự động từ chính các file đó.

#### `push_data.sh` (chạy trên máy của bạn)

```bash
#!/usr/bin/env bash
# Chạy trên MÁY CỦA BẠN (không phải máy Vast).
# Đẩy phần test của VITON-HD (~610 MB) và các script lên máy Vast.
# Cách dùng: bash scripts/vast/push_data.sh <PORT> <IP>
#   (PORT, IP lấy từ nút SSH trên trang Instances của Vast.ai)
set -euo pipefail

PORT=$1
HOST=$2
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SRC=$ROOT/zalando-hd-resized
SSH="ssh -p $PORT root@$HOST"

# rsync cần có ở cả hai đầu
$SSH "command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync)"
$SSH "mkdir -p /workspace/VITON-HD/test /workspace/scripts"

# inference.py đọc <data_dir>/test_pairs.txt và <data_dir>/test/<thư mục con>
rsync -avP -e "ssh -p $PORT" "$SRC/test_pairs.txt" "root@$HOST:/workspace/VITON-HD/"
rsync -avP -e "ssh -p $PORT" \
  "$SRC/test/image" "$SRC/test/cloth" "$SRC/test/agnostic-mask" "$SRC/test/image-densepose" \
  "root@$HOST:/workspace/VITON-HD/test/"
rsync -avP -e "ssh -p $PORT" "$ROOT/scripts/vast/" "root@$HOST:/workspace/scripts/"

echo "Xong. Tiếp theo: ssh -p $PORT root@$HOST  rồi chạy  bash /workspace/scripts/setup_env.sh"
```

#### `setup_env.sh` (cài IDM-VTON)

```bash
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
```

#### `run_eval.sh` (chạy IDM-VTON + tính metric)

```bash
#!/usr/bin/env bash
# Chạy trên MÁY VAST, sau setup_env.sh.
# Chạy IDM-VTON pretrained (paired) trên N mẫu test, đo VRAM đỉnh, thời gian/ảnh, SSIM/LPIPS.
#   bash run_eval.sh            -> chạy thử 10 mẫu
#   N=all bash run_eval.sh      -> baseline đầy đủ 2.032 mẫu
# Thông số giữ đúng inference.sh gốc: 1024x768, 30 steps, seed 42, guidance 2.0, batch 2.
set -euo pipefail

WORK=${WORK:-/workspace}
N=${N:-10}
BATCH=${BATCH:-2}
DATA=$WORK/VITON-HD
OUT=$WORK/results/paired_n$N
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
      --mixed_precision no --dynamo_backend no inference.py \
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
  echo "n_samples=$N"; echo "batch=$BATCH"
  echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
  echo "idm_vton_commit=$(git -C "$WORK/IDM-VTON" rev-parse HEAD)"
  echo "args=--width 768 --height 1024 --num_inference_steps 30 --seed 42 --guidance_scale 2.0 (paired)"
  uv pip freeze
} > "$OUT/run_config.txt"

python "$WORK/scripts/compute_metrics.py" --pred_dir "$OUT/images" --gt_dir "$DATA/test/image" \
  --start_time "$(cat "$OUT/start_time.txt")" --vram_log "$OUT/vram_log.txt" --batch "$BATCH" \
  --out "$OUT/metrics.json"
```

#### `setup_catvton.sh` (cài CatVTON)

```bash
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
cp "$WORK/VITON-HD/test_pairs.txt" "$WORK/catvton_data/test_pairs_unpaired.txt"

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
```

#### `catvton_infer.py` (bọc ngoài inference.py của CatVTON để chọn checkpoint)

```python
"""Chạy inference.py gốc của CatVTON nhưng cho chọn checkpoint qua biến môi trường CATVTON_CKPT.

inference.py gốc luôn lấy checkpoint trùng tên dataset ("vitonhd" = vitonhd-16k-512),
nên muốn chạy bản 1024 ("mix" = mix-48k-1024) trên VITON-HD phải đổi tham số này.
Không sửa file nào của repo gốc. Chạy từ thư mục repo CatVTON.
"""
import os
import sys

sys.path.insert(0, os.getcwd())  # để import được inference.py, model/ của repo CatVTON

import inference
from model.pipeline import CatVTONPipeline

CKPT = os.environ.get("CATVTON_CKPT", "vitonhd")
_original_init = CatVTONPipeline.__init__


def _init_with_ckpt(self, *args, attn_ckpt_version=None, **kwargs):
    _original_init(self, *args, attn_ckpt_version=CKPT, **kwargs)


CatVTONPipeline.__init__ = _init_with_ckpt

if __name__ == "__main__":
    inference.main()
```

#### `run_catvton.sh` (chạy CatVTON + tính metric)

```bash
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
```

#### `queue_compare.sh` (tự chạy CatVTON sau khi IDM-VTON xong)

```bash
#!/usr/bin/env bash
# Chạy trên MÁY VAST, trong tmux. Chờ baseline IDM-VTON (tmux "base") xong rồi tự chạy tiếp:
#   1. metric IDM-VTON ở 512x384 (để so với CatVTON checkpoint 512)
#   2. CatVTON checkpoint vitonhd, đủ 2.032 mẫu, 512x384
#   3. (tuỳ chọn, RUN_MIX=1) CatVTON checkpoint mix, 1024x768
set -euo pipefail

WORK=${WORK:-/workspace}
while tmux has-session -t base 2>/dev/null; do sleep 60; done

IDM=$WORK/results/paired_nall
"$WORK/venv/bin/python" "$WORK/scripts/compute_metrics.py" --pred_dir "$IDM/images" \
  --gt_dir "$WORK/VITON-HD/test/image" --size 384 512 --out "$IDM/metrics_384x512.json"

N=all CKPT=vitonhd bash "$WORK/scripts/run_catvton.sh"

if [ "${RUN_MIX:-0}" = "1" ]; then
  N=all CKPT=mix bash "$WORK/scripts/run_catvton.sh"
fi
```

#### `compute_fid.py` (FID, KID; chạy trên máy của bạn bằng CPU)

Cách chạy (môi trường Python có `torch`, `clean-fid`):

```bash
python scripts/compute_fid.py --pred_dir results/paired_nall/images \
  --gt_dir zalando-hd-resized/test/image --out results/paired_nall/fid_1024.json
python scripts/compute_fid.py --pred_dir results/paired_nall/images \
  --gt_dir zalando-hd-resized/test/image --height 512 --out results/paired_nall/fid_512.json
python scripts/compute_fid.py --pred_dir results/catvton_vitonhd_paired_nall/images/ \
  --gt_dir zalando-hd-resized/test/image --height 512 --out results/catvton_vitonhd_paired_nall/fid_512.json
```

Kiểm tra script: so 50 ảnh gốc với chính nó cho FID = 0 (đúng như kỳ vọng).

```python
"""FID và KID giữa tập ảnh sinh ra và tập ảnh gốc VITON-HD (dùng clean-fid, giống eval.py của CatVTON).

Khác SSIM/LPIPS (so từng cặp ảnh), FID/KID so HAI PHÂN PHỐI ảnh: đưa từng ảnh qua mạng InceptionV3,
lấy vector đặc trưng 2048 chiều, rồi đo khoảng cách giữa phân phối đặc trưng của ảnh sinh ra và ảnh thật.
Chỉ lấy những ảnh gốc có cùng tên với ảnh sinh ra để hai tập có cùng số lượng.
--height: đưa cả hai tập về cùng chiều cao (LANCZOS, giữ tỉ lệ) trước khi tính, dùng khi so các model
khác độ phân giải. Chạy được trên CPU.
"""
import argparse
import json
import os
import tempfile

import torch
from cleanfid import fid
from PIL import Image


def prepare(src_dir, names, dst_dir, height):
    os.makedirs(dst_dir)
    for name in names:
        src = os.path.join(src_dir, name)
        if height is None:
            os.symlink(os.path.abspath(src), os.path.join(dst_dir, name))
            continue
        img = Image.open(src).convert("RGB")
        if img.height != height:
            img = img.resize((round(img.width * height / img.height), height), Image.LANCZOS)
        img.save(os.path.join(dst_dir, os.path.splitext(name)[0] + ".png"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred_dir", required=True)
    p.add_argument("--gt_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--height", type=int)
    p.add_argument("--num_workers", type=int, default=8)
    args = p.parse_args()

    names = sorted(f for f in os.listdir(args.pred_dir) if f.endswith((".jpg", ".png")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with tempfile.TemporaryDirectory() as tmp:
        pred, gt = os.path.join(tmp, "pred"), os.path.join(tmp, "gt")
        prepare(args.pred_dir, names, pred, args.height)
        prepare(args.gt_dir, names, gt, args.height)
        kwargs = dict(mode="clean", num_workers=args.num_workers, device=device, verbose=False)
        fid_score = fid.compute_fid(pred, gt, **kwargs)
        kid_score = fid.compute_kid(pred, gt, **kwargs)

    summary = {
        "n_images": len(names),
        "height": args.height or "original",
        "fid": round(float(fid_score), 3),
        "kid_x1000": round(float(kid_score) * 1000, 3),
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

#### `compute_metrics.py` (SSIM, LPIPS, thời gian, VRAM)

```python
"""SSIM / LPIPS (paired) giữa ảnh sinh ra và ảnh gốc VITON-HD, kèm VRAM đỉnh và thời gian/ảnh.

Ảnh sinh ra được inference.py lưu cùng tên với ảnh người gốc, nên ghép cặp theo tên file.
SSIM: torchmetrics, ảnh RGB [0,1], mặc định ở độ phân giải của ảnh sinh ra
(--size W H để đưa cả hai ảnh về cùng độ phân giải khi so các model khác độ phân giải).
LPIPS: gói lpips, mạng AlexNet, ảnh [-1,1].
"""
import argparse
import csv
import json
import os

import lpips
import numpy as np
import torch
from PIL import Image
from torchmetrics.image import StructuralSimilarityIndexMeasure


def load(path, size=None):
    img = Image.open(path).convert("RGB")
    if size is not None and img.size != size:
        img = img.resize(size, Image.BICUBIC)
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(255).unsqueeze(0)


def timing(pred_dir, names, start_time, batch):
    # Mỗi batch lưu ảnh xong cùng lúc -> khoảng cách giữa các lần lưu = thời gian sinh ảnh
    mtimes = sorted(os.path.getmtime(os.path.join(pred_dir, n)) for n in names)
    result = {"load_and_first_batch_s": round(mtimes[0] - start_time, 1)}
    if len(mtimes) > batch:
        result["sec_per_image"] = round((mtimes[-1] - mtimes[batch - 1]) / (len(mtimes) - batch), 2)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred_dir", required=True)
    p.add_argument("--gt_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--start_time", type=float)
    p.add_argument("--vram_log")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--size", type=int, nargs=2, metavar=("W", "H"))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device)

    names = sorted(f for f in os.listdir(args.pred_dir) if f.endswith(".jpg"))
    rows = []
    with torch.no_grad():
        for name in names:
            size = tuple(args.size) if args.size else None
            pred = load(os.path.join(args.pred_dir, name), size=size).to(device)
            gt = load(os.path.join(args.gt_dir, name), size=(pred.shape[3], pred.shape[2])).to(device)
            rows.append({
                "image": name,
                "ssim": ssim(pred, gt).item(),
                "lpips": lpips_fn(pred * 2 - 1, gt * 2 - 1).item(),
            })

    with open(os.path.splitext(args.out)[0] + "_per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "ssim", "lpips"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "n_images": len(rows),
        "eval_size": f"{pred.shape[3]}x{pred.shape[2]}",
        "ssim_mean": round(float(np.mean([r["ssim"] for r in rows])), 4),
        "lpips_mean": round(float(np.mean([r["lpips"] for r in rows])), 4),
    }
    if args.vram_log:
        with open(args.vram_log) as f:
            summary["peak_vram_mib"] = max(int(line) for line in f if line.strip().isdigit())
    if args.start_time:
        summary.update(timing(args.pred_dir, names, args.start_time, args.batch))

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## 5. Kết quả và cách đọc

### 5.1. Baseline IDM-VTON @1024×768

- **SSIM 0,8631, LPIPS 0,1017** trên 2.032 ảnh.
- Một bài báo khác đo IDM-VTON trên VITON-HD được SSIM 0,8635, rất gần với con số ở đây. LPIPS ở đây
  cao hơn con số các bài báo ghi; nguyên nhân có thể do mỗi bài dùng cài đặt LPIPS khác nhau
  (mạng AlexNet hay VGG, độ phân giải). **Chưa kiểm chứng**, nên trong đồ án chỉ so các model do
  chính mình chạy bằng cùng một code metric.
- **FID 6,11, KID×1000 1,11** (paired). Một bài báo khác đo IDM-VTON được FID 6,45; con số ở đây
  gần với mức đó, cho thấy cách đo hợp lý (vẫn chưa so trực tiếp được vì khác protocol).
- VRAM 25,6 GB với batch 2. GPU 24 GB (RTX 4090/3090) phải chạy batch 1.

![Hình 1. IDM-VTON: ảnh áo | ảnh gốc | ảnh sinh ra](results/figures/idm_vton_samples.jpg)

_Hình 1. Mỗi hàng: ảnh áo · ảnh gốc (ground truth) · ảnh IDM-VTON sinh ra. Họa tiết hoa, khuôn mặt,
tư thế, quần và nền được giữ đúng._

### 5.2. IDM-VTON và CatVTON @512×384

| | IDM-VTON | CatVTON | Chênh lệch |
|---|---|---|---|
| SSIM trung bình | **0,8697** | 0,8289 | +0,041 cho IDM-VTON |
| LPIPS trung bình | **0,0820** | 0,1122 | −0,030 cho IDM-VTON |
| FID (cả tập) | **6,21** | 11,51 | IDM-VTON thấp hơn ~46% |
| KID×1000 (cả tập) | **1,16** | 7,17 | IDM-VTON thấp hơn ~6 lần |
| Số ảnh IDM-VTON tốt hơn (SSIM) | **2.000 / 2.032 (98,4%)** | | |
| Số ảnh IDM-VTON tốt hơn (LPIPS) | **1.950 / 2.032 (96,0%)** | | |
| Giây/ảnh | 7,55 (1024×768) | **1,51** (512×384) | CatVTON nhanh hơn, nhưng sinh ảnh nhỏ hơn 4 lần → không so ngang hàng |
| VRAM | 25,6 GB | **7,7 GB** | CatVTON nhẹ hơn ~3 lần |

**Cách đọc:** chênh lệch trung bình 0,03–0,04 nghe nhỏ, nhưng IDM-VTON thắng ở **gần như mọi ảnh**, nên
đây không phải do vài ảnh ngoại lệ kéo trung bình lên. Độ lệch chuẩn (~0,06 SSIM) lớn hơn chênh lệch
trung bình vì độ khó giữa các ảnh khác nhau nhiều, nhưng trên **từng cặp ảnh** thì IDM-VTON gần như
luôn tốt hơn.

![Hình 2. So sánh IDM-VTON và CatVTON](results/figures/idm_vs_catvton.jpg)

_Hình 2. Mỗi hàng: ảnh áo · ảnh gốc · IDM-VTON · CatVTON. Hàng 1: IDM-VTON giữ đúng họa tiết hoa lớn,
CatVTON làm hoa nhỏ và nhòe, cổ voan nhạt đi. Hàng 3: IDM-VTON giữ texture óng và nhãn nhỏ trên áo,
CatVTON làm vải phẳng và mất nhãn._

**Lưu ý khi trình bày:** một số bài báo khác (ví dụ bài CatVTON) báo cáo CatVTON cao hơn IDM-VTON. Các
bài đó dùng cách đo khác (độ phân giải, cài đặt metric, có `repaint`). Trong đồ án nên nói: _"dưới
cùng một protocol do chúng tôi kiểm soát, IDM-VTON cho kết quả tốt hơn"_, không nên nói IDM-VTON tốt
hơn tuyệt đối.

### 5.3. Phân tích lỗi (3 ảnh IDM-VTON có LPIPS tệ nhất)

![Hình 3. Các trường hợp IDM-VTON làm tệ nhất](results/figures/idm_vton_failures.jpg)

_Hình 3. Mỗi hàng: ảnh áo · ảnh gốc · IDM-VTON._

| Ảnh | LPIPS | Kiểu lỗi | Nguyên nhân |
|---|---|---|---|
| 04611 | 0,285 | Chữ "MOMENTS" trên áo bị méo thành ký hiệu khác | Mô hình diffusion nói chung yếu khi vẽ chữ nhỏ |
| 12818 | 0,292 | Áo nhiều lớp: người mặc cardigan ngoài, ảnh áo là áo trong → model bỏ luôn lớp cardigan | Dữ liệu mơ hồ: ground truth có 2 lớp áo, input chỉ có 1 |
| 10380 | 0,260 | Ảnh chụp từ sau lưng → model vẽ họa tiết mặt trước lên lưng áo | Ảnh áo chỉ có mặt trước; mặt sau áo thật là màu trơn |

Ba kiểu lỗi này (chữ, nhiều lớp áo, góc chụp sau lưng) là hướng cụ thể để phân tích trong đồ án và
để kiểm tra lại sau khi fine-tune.

---

## 6. Hạn chế

1. **CatVTON chỉ được đo ở 512×384.** Checkpoint 1024×768 (`mix-48k-1024`) chưa chạy (cần ~$10 thêm).
   Nếu hội đồng hỏi "nếu CatVTON chạy ở 1024 thì sao", đây là thí nghiệm còn thiếu.
2. **Chỉ chế độ paired**: FID/KID mới tính ở chế độ paired; chưa đo ở chế độ unpaired (người mặc
   áo khác) như các bài báo (cần chạy lại inference với `--unpaired`, tốn thêm GPU).
3. **Chỉ một seed** cho mỗi model; chưa đo độ dao động giữa các seed.
4. **Tốc độ bị ảnh hưởng bởi GPU quá nhiệt** (86–90°C, xung nhịp 345–960 MHz); số giây/ảnh chỉ dùng để
   so tương đối, không nên xem là tốc độ chuẩn của H100.
5. **Mask và DensePose lấy sẵn từ dataset**; chưa kiểm tra pipeline với ảnh người dùng thật.

---

## 7. Chi phí và sự cố

- Máy: Vast.ai, H100 SXM 80GB, New Jersey, $2,708/giờ. Tổng khoảng 5,6 giờ GPU ≈ **$15**
  (chưa tính phí băng thông và lưu trữ).
- **Sự cố 1: SSH key.** Key thêm vào tài khoản sau khi thuê máy không áp dụng cho máy đó; phải ghi
  thẳng vào `/root/.ssh/authorized_keys` qua Jupyter Terminal.
- **Sự cố 2: Python hệ thống bị khoá** (`EXTERNALLY-MANAGED`), nên script dùng `uv` có sẵn trên máy
  để tạo venv riêng.
- **Sự cố 3: GPU quá nhiệt** làm baseline mất ~4,3 giờ thay vì ~2,8 giờ (tốn thêm ~$4).
- **Sự cố 4:** checkpoint VITON-HD của CatVTON train ở 512×384 (không phải 1024), nên phải so ở 512×384.

---

## 8. Bước tiếp theo

1. (Tuỳ chọn) Chạy CatVTON `mix` @1024×768 để so ở đúng độ phân giải của IDM-VTON.
2. Đo chi phí fine-tune IDM-VTON (train thử ~50 bước: VRAM, giây/bước), đây là decision gate.
3. Kiểm tra pipeline với ảnh người dùng thật (tự chạy parsing, OpenPose, DensePose).

---

## Phụ lục: Baseline zero-shot SigLIP2 (đóng góp thứ 2)

Chạy cùng buổi, trên tập pilot H&M **T-shirt + Trousers** (8.004 ảnh, chia theo mã sản phẩm:
train 6.302 / val 863 / test 839). Câu truy vấn = `"<màu> <tên sản phẩm>. <mô tả>"`, viết thường,
độ dài 64 token (theo hướng dẫn của SigLIP2). Code: `scripts/vast/hm_make_pilot.py`,
`siglip_zeroshot.py`, `run_siglip_zeroshot.sh`. Kết quả: `results/siglip_zeroshot/`.

| Model (test, 839 sản phẩm) | Văn bản → ảnh R@1 / R@5 / R@10 | Ảnh → văn bản R@1 / R@5 / R@10 |
|---|---|---|
| siglip2-base-patch16-256 | 35,3 / 65,8 / 76,8 | 33,9 / 61,0 / 73,9 |
| siglip2-large-patch16-256 | 37,3 / 67,2 / 78,9 | 35,3 / 65,6 / 77,2 |
| siglip2-so400m-patch14-384 | 40,6 / 72,2 / 82,2 | 42,8 / 70,6 / 82,2 |

R@K = tỉ lệ câu truy vấn có sản phẩm đúng nằm trong K kết quả đầu tiên (trong 839 sản phẩm).
Chưa đo truy vấn tiếng Việt.
