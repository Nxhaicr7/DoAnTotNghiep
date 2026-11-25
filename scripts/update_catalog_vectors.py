"""Tính lại vector ảnh cho một số sản phẩm sau khi sửa đường dẫn cloth trong pairs_final_all.jsonl.

Ví dụ:
  python scripts/update_catalog_vectors.py 1050182974 1064395767

File vector giữ nguyên thứ tự và số dòng; mọi dòng của các product id được chỉ định đều được cập nhật.
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor


MODEL = "google/siglip2-so400m-patch14-384"


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--pairs", default="data/pairs_final_all.jsonl")
    parser.add_argument("--vectors", default="train_data/siglip/catalog_siglip2-so400m-patch14-384.pt")
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.pairs)]
    requested = set(args.ids)
    indices = [index for index, row in enumerate(rows) if str(row["id"]) in requested]
    found = {str(rows[index]["id"]) for index in indices}
    assert found == requested, f"Không tìm thấy id: {sorted(requested - found)}"

    vectors = torch.load(args.vectors, map_location="cpu")
    assert len(vectors) == len(rows), f"Lệch số dòng: vectors={len(vectors)}, pairs={len(rows)}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, dtype=dtype)
    vision_model = model.vision_model.to(device).eval()
    del model

    for start in range(0, len(indices), 32):
        batch_indices = indices[start:start + 32]
        images = [Image.open(rows[index]["cloth"]).convert("RGB") for index in batch_indices]
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device, dtype)
        batch_vectors = F.normalize(vision_model(pixel_values=pixels).pooler_output.float(), dim=-1).half().cpu()
        vectors[batch_indices] = batch_vectors

    temporary = args.vectors + ".tmp"
    torch.save(vectors, temporary)
    os.replace(temporary, args.vectors)
    print(f"{args.vectors}: cập nhật {len(indices)} dòng / {len(found)} sản phẩm")


if __name__ == "__main__":
    main()
