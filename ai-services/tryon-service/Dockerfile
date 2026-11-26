# Cần GPU NVIDIA (driver hỗ trợ CUDA 12.1). UNet đã fine-tune và checkpoint DensePose/SCHP không nằm trong image,
# mount vào models/tryon-unet và /opt/vton_bench/cat_ckpt (xem README.md).
FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# code DeCo-VTON và CatVTON (detectron2, densepose), ghim đúng commit đã kiểm. Repo CatVTON đã đổi tên thành CatVTON-Page
# và nhánh chính chỉ còn README, nên phải lấy theo mã commit.
WORKDIR /opt/vton_bench
RUN git init -q deco_src && cd deco_src \
 && git fetch -q --depth 1 https://github.com/Levinna/DeCo-VTON d57a40e616562e90733a1b7d45d3df8b5f92e24c \
 && git checkout -q FETCH_HEAD && rm -rf .git \
 && cd .. && git init -q catvton_src && cd catvton_src \
 && git fetch -q --depth 1 https://github.com/Zheng-Chong/CatVTON-Page 7818397f25613beedb3d861a34769f607cfcf3b1 \
 && git checkout -q FETCH_HEAD && rm -rf .git
ENV VTON_BENCH=/opt/vton_bench

WORKDIR /app
COPY requirements.txt .
# pip 23 có sẵn trong image đọc sai metadata typing-extensions của index PyTorch → nâng pip trước
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121 \
 && pip install --no-cache-dir -r requirements.txt
COPY . .

EXPOSE 8001
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]
