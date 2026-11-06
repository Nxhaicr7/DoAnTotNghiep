"""Gắn / lưu / nạp LoRA cho TryonNet của IDM-VTON. Dùng chung cho train_lora.py và idm_infer_lora.py.

LoRA: thay vì sửa ma trận W của lớp attention, học thêm hai ma trận nhỏ A (r x d) và B (d x r):
W' = W + (alpha / r) * B @ A. B khởi tạo bằng 0 nên lúc đầu model y hệt bản gốc.
Chỉ gắn vào to_q/to_k/to_v/to_out.0 trong down/mid/up blocks — KHÔNG gắn vào Resampler của IP-Adapter
(encoder_hid_proj) dù nó cũng có lớp tên to_q.
"""
import torch
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import load_file, save_file

TARGET = r".*(down_blocks|mid_block|up_blocks).*\.(to_q|to_k|to_v|to_out\.0)"


def add_lora(unet, rank):
    config = LoraConfig(r=rank, lora_alpha=rank, target_modules=TARGET)
    inject_adapter_in_model(config, unet)  # chỉ tham số lora_ có requires_grad
    return unet


def lora_state_dict(unet):
    return {k: v.detach().float().cpu().contiguous() for k, v in unet.state_dict().items() if "lora_" in k}


def save_lora(unet, path, rank):
    save_file(lora_state_dict(unet), path, metadata={"rank": str(rank)})


def load_lora(unet, path, merge=False):
    """Gắn LoRA (rank đọc từ file) rồi nạp trọng số; merge=True gộp B@A vào W để suy luận không chậm hơn."""
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        rank = int(f.metadata()["rank"])
    add_lora(unet, rank)
    state = load_file(path)
    expected = set(lora_state_dict(unet))
    if set(state) != expected:  # sai tên lớp = LoRA không được nạp, phải dừng ngay
        raise ValueError(f"LoRA không khớp model: thiếu {len(expected - set(state))}, thừa {len(set(state) - expected)}")
    unet.load_state_dict(state, strict=False)
    if merge:
        from peft.tuners.lora import LoraLayer
        with torch.no_grad():
            for module in unet.modules():
                if isinstance(module, LoraLayer):
                    module.merge()
    return unet
