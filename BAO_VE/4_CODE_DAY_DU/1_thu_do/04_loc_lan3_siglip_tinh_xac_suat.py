"""Phân loại zero-shot bằng SigLIP (v1 base, transformers 4.46 chưa có SigLIP2) cho các ảnh trong pairs_clean.jsonl (bổ sung filter_pairs.py, bắt lỗi mà keypoint không thấy):
ảnh ĐỒ: 1 món trải phẳng / nhiều món / cận vải-chi tiết / người mặc;  ảnh NGƯỜI: người mặc / đồ trải phẳng / cận chi tiết.
Ghi <root>/siglip_cache.json {đường dẫn ảnh: {nhãn: xác suất}}.  Chạy: classify_siglip.py <root> ..."""
import json, os, sys
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

NAME = "google/siglip-base-patch16-224"
CLOTH = ["a product photo of a single garment laid flat on a plain background",
         "a product photo of two or more garments next to each other",
         "a close-up photo of fabric texture or a clothing detail",
         "a photo of a person wearing clothes"]
PERSON = ["a photo of a person wearing clothes",
          "a product photo of a garment laid flat on a plain background",
          "a close-up photo of fabric texture or a clothing detail"]
dev = "cuda"
model = AutoModel.from_pretrained(NAME, torch_dtype=torch.float16).to(dev).eval()
proc = AutoProcessor.from_pretrained(NAME)


@torch.no_grad()
def run(paths, prompts):
    t = proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt").to(dev)
    tf = model.get_text_features(**t); tf = tf / tf.norm(dim=-1, keepdim=True)
    out = {}
    for i in range(0, len(paths), 32):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + 32]]
        x = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev, torch.float16)
        f = model.get_image_features(pixel_values=x); f = f / f.norm(dim=-1, keepdim=True)
        p = (f @ tf.T * model.logit_scale.exp() + model.logit_bias).float().softmax(-1).cpu()
        for k, path in enumerate(paths[i:i + 32]):
            out[path] = [round(v, 4) for v in p[k].tolist()]
    return out


for root in sys.argv[1:]:
    pairs = [json.loads(l) for l in open(f"{root}/pairs_clean.jsonl")]
    res = dict(cloth=run(sorted({p["cloth"] for p in pairs}), CLOTH), person=run(sorted({p["person"] for p in pairs}), PERSON),
               cloth_labels=CLOTH, person_labels=PERSON)
    json.dump(res, open(f"{root}/siglip_cache.json", "w"))
    print(root, len(res["cloth"]), len(res["person"]), flush=True)
