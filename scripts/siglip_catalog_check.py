"""Kiểm tra SigLIP2 trên CATALOG THẬT của web (pairs_final_all.jsonl, ảnh đồ trải phẳng; ~80% là shop Hàn 29cm/musinsa),
khác miền với bộ đánh giá eval_vn (shop VN). Không có đáp án từng sản phẩm → đo theo nhãn có sẵn:
  - precision@10 đúng loại (norm_cat upper/lower/dress) và đúng giới tính (chỉ tính sp có nhãn M/F) cho truy vấn kiểu "áo nam";
  - lưu ảnh top-5 của vài truy vấn màu/kiểu dáng để xem bằng mắt (results/siglip_vn/catalog_check/).
Phần ảnh của model đã train giống hệt model gốc (bị khoá) → mã hoá ảnh một lần bằng model gốc, dùng chung.
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

CAT_Q = [("áo nam", "upper", "M"), ("áo nữ", "upper", "F"), ("quần nam", "lower", "M"), ("quần nữ", "lower", "F"),
         ("áo sơ mi nam", "upper", "M"), ("áo khoác nữ", "upper", "F"), ("quần jean nữ", "lower", "F"),
         ("chân váy nữ", "lower", "F"), ("đầm nữ", "dress", "F"), ("váy liền thân dáng dài", "dress", "F")]
LOOK_Q = ["quần ống rộng nữ màu be", "áo sơ mi nam kẻ sọc", "áo len cổ lọ màu đen", "chân váy xếp ly màu trắng",
          "áo khoác da nam màu nâu", "quần jean ống suông xanh nhạt", "áo thun trơn màu xanh navy", "đầm hoa nhí",
          "áo blazer nữ màu xám", "quần short kaki nam"]


def embed(x):
    return F.normalize((x if torch.is_tensor(x) else x.pooler_output).float(), dim=-1)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="google/siglip2-so400m-patch14-384")
    p.add_argument("--models", nargs="+", default=["google/siglip2-so400m-patch14-384", "runs/siglip/so400m_all/merged"])
    p.add_argument("--out", default="results/siglip_vn/catalog_check")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows = [json.loads(l) for l in open("data/pairs_final_all.jsonl")]
    proc = AutoProcessor.from_pretrained(a.base)
    cache = f"train_data/siglip/catalog_{a.base.split('/')[-1]}.pt"
    if os.path.exists(cache):
        img = torch.load(cache)
    else:
        m = AutoModel.from_pretrained(a.base, dtype=torch.float16).cuda().eval()
        img = torch.cat([embed(m.get_image_features(pixel_values=proc(images=[Image.open(r["cloth"]).convert("RGB")
                         for r in rows[i:i + 64]], return_tensors="pt")["pixel_values"].cuda().half())).half().cpu()
                         for i in range(0, len(rows), 64)])
        torch.save(img, cache); del m
    img = img.cuda().float()

    res = {}
    for name in a.models:
        m = AutoModel.from_pretrained(name, dtype=torch.float16).cuda().eval()
        tok = lambda t: proc(text=[x.lower() for x in t], padding="max_length", max_length=64, truncation=True,
                             return_tensors="pt")["input_ids"].cuda()
        top = (embed(m.get_text_features(input_ids=tok([q for q, _, _ in CAT_Q] + LOOK_Q))) @ img.T).topk(10).indices.cpu()
        cat, gen = [], []
        for (q, c, g), t in zip(CAT_Q, top):
            hits = [rows[i] for i in t]
            cat.append(sum(h["norm_cat"] == c for h in hits) / 10)
            known = [h for h in hits if h["gender"] in "MF"]
            gen.append(sum(h["gender"] == g for h in known) / max(len(known), 1))
        res[name] = dict(cat_p10=round(100 * sum(cat) / len(cat), 1), gender_p10=round(100 * sum(gen) / len(gen), 1),
                         per_query={q: [round(100 * c), round(100 * g)] for (q, _, _), c, g in zip(CAT_Q, cat, gen)})
        tag = "ft" if name.startswith("runs") else "goc"
        for k, (q, t) in enumerate(zip(LOOK_Q, top[len(CAT_Q):])):
            ims = [Image.open(rows[i]["cloth"]).convert("RGB").resize((192, 240)) for i in t[:5]]
            grid = Image.new("RGB", (192 * 5, 240), "white")
            for j, im in enumerate(ims):
                grid.paste(im, (192 * j, 0))
            grid.save(f"{a.out}/{k:02d}_{tag}.jpg")
        del m
    json.dump(dict(look_queries=LOOK_Q, **res), open(f"{a.out}/result.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
