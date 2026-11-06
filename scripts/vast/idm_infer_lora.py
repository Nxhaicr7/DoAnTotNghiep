"""Chạy inference.py gốc của IDM-VTON với TryonNet đã gộp LoRA (đường dẫn trong biến môi trường LORA_PATH).

inference.py gốc nạp TryonNet đúng một lần bằng UNet2DConditionModel.from_pretrained; ở đây bọc hàm đó để
gắn + gộp LoRA ngay sau khi nạp. Mọi thứ khác (dữ liệu, tham số sinh ảnh, cách lưu ảnh) giữ nguyên,
nên kết quả so trực tiếp được với baseline. Không sửa file nào của repo gốc. Chạy từ thư mục repo IDM-VTON.
"""
import os
import sys

sys.path.insert(0, os.getcwd())  # inference.py, src/ của repo IDM-VTON
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # lora_utils

import inference
from lora_utils import load_lora

LORA_PATH = os.environ["LORA_PATH"]
_original_from_pretrained = inference.UNet2DConditionModel.from_pretrained


def _from_pretrained_with_lora(*args, **kwargs):
    unet = _original_from_pretrained(*args, **kwargs)
    load_lora(unet, LORA_PATH, merge=True)
    print(f"Đã gộp LoRA {LORA_PATH} vào TryonNet", flush=True)
    return unet


inference.UNet2DConditionModel.from_pretrained = _from_pretrained_with_lora

if __name__ == "__main__":
    inference.main()
