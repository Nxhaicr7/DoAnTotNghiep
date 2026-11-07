"""NDCG@10 cho các bộ đánh giá tìm kiếm có SẴN thứ hạng từng truy vấn (đề cương 5.2 yêu cầu R@1/5/10 + NDCG@10).

Mỗi truy vấn chỉ có 1 sản phẩm đúng → NDCG@10 = 1/log2(hạng+2) nếu hạng (đếm từ 0) < 10, ngược lại 0. Với 1 đáp án, NDCG chỉ là một
cách cho điểm theo hạng (đơn điệu theo hạng) — thông tin chính vẫn là R@K; NDCG có trọng số thật nằm ở bộ gán nhãn tay (mục 47).
  ~/miniconda3/envs/idvision/bin/python scripts/siglip_ndcg.py → results/siglip_vn/ndcg.json
Tiếng Việt (bằng chữ): gốc vs song ngữ đã train, cặp từng truy vấn → chênh lệch + bootstrap 95% CI (10.000 lần, seed 0).
Bằng ảnh: phần ảnh bị khoá → một model (số zero-shot của SigLIP2 gốc).
"""
import json
import math
import random


def ndcg(r):
    return 1 / math.log2(r + 2) if r < 10 else 0.0


def mean(x):
    return sum(x) / len(x)


def boot(a, b, n=10_000, seed=0):
    rng, d = random.Random(seed), [y - x for x, y in zip(a, b)]
    m = sorted(mean([d[rng.randrange(len(d))] for _ in d]) for _ in range(n))
    return [round(100 * m[int(0.025 * n)], 1), round(100 * m[int(0.975 * n)], 1)]


def main():
    out = {"note": "1 đáp án/truy vấn → NDCG@10 = 1/log2(hạng+2) trong top 10; số nhân 100"}
    goc = json.load(open("results/siglip_vn/siglip2-so400m-patch14-384_ranks.json"))
    ft = json.load(open("results/siglip_vn/ft/so400m_all_ranks.json"))
    assert goc["ids"] == ft["ids"]
    for q in ("q_short", "q_long"):
        a, b = [ndcg(r) for r in goc[q]], [ndcg(r) for r in ft[q]]
        out[f"vn_text_{q}"] = dict(n=len(a), goc=round(100 * mean(a), 1), train=round(100 * mean(b), 1),
                                   chenh=round(100 * (mean(b) - mean(a)), 1), ci95=boot(a, b))
    img = json.load(open("results/siglip_vn/image_search/ranks.json"))
    for k in ("khong_loc", "loc_dung_loai"):
        by = {}
        for r, c in zip(img[k], img["cats"]):
            by.setdefault("all", []).append(ndcg(r))
            by.setdefault(c, []).append(ndcg(r))
        out[f"image_{k}"] = {c: dict(n=len(v), ndcg10=round(100 * mean(v), 1)) for c, v in by.items()}
    json.dump(out, open("results/siglip_vn/ndcg.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
