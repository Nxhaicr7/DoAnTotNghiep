"""Đoán dáng đồ (quần/chân váy, độ dài gấu) từ ẢNH SẢN PHẨM bằng SigLIP zero-shot — dùng khi catalog chưa có thuộc tính này.
Trên web nên tính 1 lần lúc thêm sản phẩm rồi lưu vào DB (kind, hem); service nhận thẳng giá trị đó."""
import torch
from transformers import AutoModel, AutoProcessor

NAME = "google/siglip-base-patch16-224"
LABELS = {
    "lower": [("pants", "maxi", "a product photo of long trousers"), ("pants", "mini", "a product photo of shorts"),
              ("pants", "knee", "a product photo of knee-length shorts or capri pants"),
              ("skirt", "mini", "a product photo of a mini skirt"), ("skirt", "knee", "a product photo of a knee-length skirt"),
              ("skirt", "midi", "a product photo of a midi skirt"), ("skirt", "maxi", "a product photo of a long maxi skirt")],
    "dress": [("dress", "mini", "a product photo of a short mini dress"), ("dress", "knee", "a product photo of a knee-length dress"),
              ("dress", "midi", "a product photo of a midi dress"), ("dress", "maxi", "a product photo of a long maxi dress")],
}


class GarmentShape:
    def __init__(self, device="cuda"):
        self.dev = device
        self.model = AutoModel.from_pretrained(NAME, torch_dtype=torch.float16).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(NAME)
        self.text = {}
        with torch.no_grad():
            for cat, labs in LABELS.items():
                t = self.proc(text=[p for _, _, p in labs], padding="max_length", max_length=64, return_tensors="pt").to(device)
                f = self.model.get_text_features(**t)
                self.text[cat] = f / f.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def __call__(self, cloth, category):
        """Trả (kind, hem, xác suất). Áo → (None, None, 1.0)."""
        if category not in LABELS:
            return None, None, 1.0
        x = self.proc(images=[cloth], return_tensors="pt")["pixel_values"].to(self.dev, torch.float16)
        f = self.model.get_image_features(pixel_values=x)
        f = f / f.norm(dim=-1, keepdim=True)
        p = (f @ self.text[category].T * self.model.logit_scale.exp() + self.model.logit_bias).float().softmax(-1)[0]
        i = int(p.argmax())
        kind, hem, _ = LABELS[category][i]
        return kind, hem, float(p[i])
