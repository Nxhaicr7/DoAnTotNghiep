"""Bộ truy vấn tiếng Việt gán nhãn tay (PROJECT_STATUS mục 47): lấy top-10 của SigLIP2 GỐC và bản song ngữ đã train trên kho 6.116 sp
của service tìm kiếm, gộp + xáo (người chấm không biết sp do model nào trả) → trang chấm nhãn chạy offline.

  ~/miniconda3/envs/idvision/bin/python scripts/siglip_manual_pool.py
Ra: results/siglip_vn/manual_eval/runs.json   (top-10 từng model — KHÔNG mở khi đang chấm)
    results/siglip_vn/manual_eval/label.html  (mở bằng trình duyệt, ảnh đọc theo đường dẫn tương đối tới thư mục gốc repo)
Không lọc loại/giới tính (đo riêng phần hiểu chữ). Cách mã hoá chữ giống service: viết thường, max_length 64, padding max_length.
"""
import json
import random

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

MODELS = {"goc": "google/siglip2-so400m-patch14-384", "train": "runs/siglip/so400m_all/merged"}
OUT = "results/siglip_vn/manual_eval"
K = 10


@torch.no_grad()
def main():
    qs = [json.loads(l) for l in open(f"{OUT}/queries.jsonl")]
    cat = {p["id"]: p for p in map(json.loads, open("train_data/products.jsonl"))}
    idx = torch.load("train_data/siglip/search_index.pt")
    pids = sorted(set(idx["ids"]))
    pos = {p: i for i, p in enumerate(pids)}
    row_pid = torch.tensor([pos[p] for p in idx["ids"]]).cuda()
    gallery = idx["vecs"].cuda().float()
    proc = AutoProcessor.from_pretrained(MODELS["goc"])
    ids = proc(text=[q["query"].lower() for q in qs], padding="max_length", max_length=64, truncation=True,
               return_tensors="pt")["input_ids"].cuda()
    runs = {}
    for name, path in MODELS.items():
        m = AutoModel.from_pretrained(path, dtype=torch.float16).cuda().eval()
        t = m.get_text_features(input_ids=ids)
        t = F.normalize((t if torch.is_tensor(t) else t.pooler_output).float(), dim=-1)
        s = t @ gallery.T
        prod = torch.full((len(qs), len(pids)), -2.0, device="cuda")
        prod.scatter_reduce_(1, row_pid.expand(len(qs), -1), s, "amax")  # điểm sản phẩm = ảnh cao nhất (giống service)
        runs[name] = {q["id"]: [pids[i] for i in top] for q, top in zip(qs, prod.topk(K).indices.tolist())}
        del m
        torch.cuda.empty_cache()
    json.dump(dict(models=MODELS, k=K, runs=runs), open(f"{OUT}/runs.json", "w"), ensure_ascii=False)

    pool = []
    for q in qs:
        items = sorted(set(runs["goc"][q["id"]]) | set(runs["train"][q["id"]]))
        random.Random(q["id"]).shuffle(items)
        pool.append(dict(id=q["id"], query=q["query"], items=[dict(
            pid=p, img="../../../" + cat[p]["images"]["product"][0], name=cat[p]["name_vi"] or cat[p]["name"]) for p in items]))
    n = sum(len(p["items"]) for p in pool)
    html = open("scripts/manual_label_template.html").read().replace("__POOL__", json.dumps(pool, ensure_ascii=False))
    open(f"{OUT}/label.html", "w").write(html)
    print(f"{len(qs)} truy vấn, {n} sp cần chấm (trung bình {n / len(qs):.1f}/truy vấn) → {OUT}/label.html")


if __name__ == "__main__":
    main()
