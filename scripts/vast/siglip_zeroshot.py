"""Baseline zero-shot SigLIP2 cho retrieval trên tập pilot H&M (chưa fine-tune).

Mỗi sản phẩm có 1 ảnh + 1 câu mô tả. Trên một split (mặc định test):
  text->image: với mỗi câu mô tả, xếp hạng toàn bộ ảnh trong split, đúng nếu ảnh của chính sản phẩm đó nằm trong top K
  image->text: ngược lại.
Theo hướng dẫn SigLIP2: text viết thường, padding="max_length", max_length=64.
"""
import argparse
import csv
import json
import os

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor


def recall_at_k(sim, ks=(1, 5, 10)):
    # sim[i, j]: điểm giữa truy vấn i và ứng viên j; đáp án đúng của truy vấn i là ứng viên i
    target = sim.diag().unsqueeze(1)
    rank = (sim > target).sum(dim=1)  # số ứng viên có điểm cao hơn đáp án đúng
    result = {f"R@{k}": round((rank < k).float().mean().item() * 100, 2) for k in ks}
    result["median_rank"] = int(rank.median().item()) + 1
    return result


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="/workspace/hm/pilot/pilot.csv")
    p.add_argument("--images", default="/workspace/hm/pilot/images")
    p.add_argument("--split", default="test")
    p.add_argument("--model", default="google/siglip2-base-patch16-256")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    rows = [r for r in csv.DictReader(open(args.csv)) if r["split"] == args.split]
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.float16).cuda().eval()
    processor = AutoProcessor.from_pretrained(args.model)

    image_emb, text_emb = [], []
    for i in range(0, len(rows), args.batch):
        batch = rows[i:i + args.batch]
        images = [Image.open(os.path.join(args.images, r["article_id"] + ".jpg")).convert("RGB") for r in batch]
        pixel = processor(images=images, return_tensors="pt")["pixel_values"].cuda().half()
        image_emb.append(F.normalize(model.get_image_features(pixel_values=pixel).float(), dim=-1))
        tokens = processor(text=[r["text"].lower() for r in batch], padding="max_length", max_length=64,
                           truncation=True, return_tensors="pt")["input_ids"].cuda()
        text_emb.append(F.normalize(model.get_text_features(input_ids=tokens).float(), dim=-1))
    image_emb, text_emb = torch.cat(image_emb), torch.cat(text_emb)

    sim = text_emb @ image_emb.T
    summary = {
        "model": args.model,
        "split": args.split,
        "n": len(rows),
        "text_to_image": recall_at_k(sim),
        "image_to_text": recall_at_k(sim.T),
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
