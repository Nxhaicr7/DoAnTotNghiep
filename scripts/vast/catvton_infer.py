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
