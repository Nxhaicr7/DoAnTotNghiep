"""Đánh giá TÌM BẰNG ẢNH trên catalog web (pairs_final_all.jsonl): truy vấn = ảnh NGƯỜI MẶC sản phẩm (ảnh đầu tiên của mỗi sản phẩm),
kho = ảnh sản phẩm trải phẳng (mỗi sản phẩm có thể nhiều ảnh → điểm sản phẩm = ảnh cao nhất), đúng = đúng sản phẩm đó. R@1/5/10.
Báo 2 kiểu: không lọc, và lọc đúng loại (như khi người dùng chọn loại áo/quần trên web — ảnh người có cả áo lẫn quần).
Phần ảnh của model bị khoá khi train → kết quả giống hệt SigLIP2 so400m gốc (đây là số zero-shot của phần ảnh).
LƯU Ý khi báo cáo: ảnh người cùng buổi chụp với ảnh sản phẩm của shop → số này LẠC QUAN hơn ảnh người dùng tự chụp.
Chạy (thư mục gốc, env idvision): python scripts/siglip_image_search_eval.py → results/siglip_vn/image_search/result.json (+ ranks.json)
"""
import json
import os
from collections import defaultdict

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

M = "runs/siglip/so400m_all/merged"
OUT = "results/siglip_vn/image_search"


@torch.no_grad()
def main():
    os.makedirs(OUT, exist_ok=True)
    rows = [json.loads(l) for l in open("data/pairs_final_all.jsonl")]
    idx = torch.load("train_data/siglip/search_index.pt")  # kho = index của service (đã bỏ ảnh trùng)
    pids = sorted(set(idx["ids"]))
    pos = {p: i for i, p in enumerate(pids)}
    row_pid = torch.tensor([pos[p] for p in idx["ids"]]).cuda()
    gallery = idx["vecs"].cuda().float()
    first = {}
    for r in rows:
        first.setdefault(r["id"], r)
    proc = AutoProcessor.from_pretrained(M)
    vis = AutoModel.from_pretrained(M, dtype=torch.float16).vision_model.cuda().eval()
    pcat = [idx["meta"][p]["category"] for p in pids]
    cat_mask = {c: torch.tensor([x != c for x in pcat]).cuda() for c in set(pcat)}  # True = khác loại
    ranks, ranks_f, cats = [], [], []
    for i in range(0, len(pids), 32):
        batch = [first[p] for p in pids[i:i + 32]]
        pv = proc(images=[Image.open(r["person"]).convert("RGB") for r in batch], return_tensors="pt")["pixel_values"]
        q = F.normalize(vis(pixel_values=pv.cuda().half()).pooler_output.float(), dim=-1)
        s = q @ gallery.T                                                   # (B, số ảnh)
        prod = torch.full((len(batch), len(pids)), -2.0, device="cuda")
        prod.scatter_reduce_(1, row_pid.expand(len(batch), -1), s, "amax")  # điểm sản phẩm = ảnh cao nhất
        truth = torch.tensor([pos[r["id"]] for r in batch]).cuda()
        ranks += (prod > prod.gather(1, truth[:, None])).sum(1).tolist()    # số sản phẩm điểm cao hơn đáp án
        prod[torch.stack([cat_mask[pcat[pos[r["id"]]]] for r in batch])] = -2  # người dùng chọn đúng loại (tham số category)
        ranks_f += (prod > prod.gather(1, truth[:, None])).sum(1).tolist()
        cats += [r["norm_cat"] for r in batch]
    res = {}
    for name, rk in (("khong_loc", ranks), ("loc_dung_loai", ranks_f)):
        by = defaultdict(list)
        for r, c in zip(rk, cats):
            by["all"].append(r)
            by[c].append(r)
        res[name] = {c: dict(n=len(v), **{f"R@{k}": round(100 * sum(x < k for x in v) / len(v), 1) for k in (1, 5, 10)})
                     for c, v in by.items()}
    json.dump(dict(ids=pids, cats=cats, khong_loc=ranks, loc_dung_loai=ranks_f), open(f"{OUT}/ranks.json", "w"))  # → scripts/siglip_ndcg.py
    json.dump(dict(note="truy vấn = ảnh người mặc (cùng buổi chụp của shop), kho = ảnh trải phẳng; lạc quan hơn ảnh người dùng",
                   gallery_products=len(pids), **res), open(f"{OUT}/result.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
