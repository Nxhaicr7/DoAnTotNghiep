"""Zero-shot SigLIP2 trên bộ tìm kiếm tiếng Việt (results/siglip_vn/eval_vn.jsonl, tạo bởi
scripts/data/make_vn_retrieval_eval.py). Chạy LOCAL (RTX 4060 8 GB).

text→image: mỗi truy vấn xếp hạng TOÀN BỘ ảnh trong bộ, đúng nếu ảnh của chính sản phẩm đó trong top K.
Đo cho q_short (tên, giống người dùng gõ) và q_long (tên + mô tả); thêm R@K theo img_type (flat / first).
Đo triển khai: VRAM đỉnh khi chỉ nạp model + mã hoá 1 truy vấn, thời gian mã hoá 1 truy vấn (trung bình 50 lần).
Cách gọi model giống scripts/vast/siglip_zeroshot.py (viết thường, max_length 64).
"""
import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor


def ranks(sim):
    return (sim > sim.diag().unsqueeze(1)).sum(dim=1)


def recall(rank, ks=(1, 5, 10)):
    out = {f"R@{k}": round((rank < k).float().mean().item() * 100, 1) for k in ks}
    out["median_rank"] = int(rank.median().item()) + 1
    return out


def embed(x):
    # transformers 5 trả về output object, bản cũ trả tensor
    return F.normalize((x if torch.is_tensor(x) else x.pooler_output).float(), dim=-1)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="results/siglip_vn/eval_vn.jsonl")
    p.add_argument("--model", default="google/siglip2-base-patch16-256")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int, help="lấy ngẫu nhiên N sản phẩm (seed 0) để cỡ bộ ảnh khớp H&M test = 839")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    rows = [json.loads(l) for l in open(a.data)]
    if a.limit:
        rows = random.Random(0).sample(rows, a.limit)
    torch.cuda.reset_peak_memory_stats()
    model = AutoModel.from_pretrained(a.model, torch_dtype=torch.float16).cuda().eval()
    proc = AutoProcessor.from_pretrained(a.model)
    tok = lambda texts: proc(text=[t.lower() for t in texts], padding="max_length", max_length=64,
                             truncation=True, return_tensors="pt")["input_ids"].cuda()

    # triển khai: web chỉ cần mã hoá truy vấn (ảnh sản phẩm mã hoá trước, lưu sẵn)
    q = tok([rows[0]["q_short"]])
    embed(model.get_text_features(input_ids=q)); torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        embed(model.get_text_features(input_ids=q))
    torch.cuda.synchronize()
    query_ms = (time.time() - t0) / 50 * 1000
    vram_query = torch.cuda.max_memory_allocated() / 2**30

    img, short, long_ = [], [], []
    for i in range(0, len(rows), a.batch):
        b = rows[i:i + a.batch]
        px = proc(images=[Image.open(r["image"]).convert("RGB") for r in b], return_tensors="pt")["pixel_values"]
        img.append(embed(model.get_image_features(pixel_values=px.cuda().half())))
        short.append(embed(model.get_text_features(input_ids=tok([r["q_short"] for r in b]))))
        long_.append(embed(model.get_text_features(input_ids=tok([r["q_long"] for r in b]))))
    img, short, long_ = torch.cat(img), torch.cat(short), torch.cat(long_)

    res = {"model": a.model, "n": len(rows), "query_ms": round(query_ms, 1), "vram_query_gb": round(vram_query, 2),
           "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    per_query = {}  # thứ hạng từng truy vấn → so 2 model bằng McNemar
    for name, t in (("q_short", short), ("q_long", long_)):
        r = ranks(t @ img.T).cpu()
        per_query[name] = r.tolist()
        res[name] = recall(r)
        for typ in ("flat", "first"):
            idx = torch.tensor([x["img_type"] == typ for x in rows])
            res[f"{name}_{typ}"] = recall(r[idx]) | {"n": int(idx.sum())}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    json.dump(dict(ids=[r["id"] for r in rows], **per_query), open(a.out.replace(".json", "_ranks.json"), "w"))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
