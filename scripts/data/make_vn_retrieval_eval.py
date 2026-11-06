"""Bộ đánh giá tìm kiếm TIẾNG VIỆT cho SigLIP2 (text tiếng Việt → ảnh sản phẩm), lấy từ shop Việt đã crawl.

Nguồn (chữ gốc của shop, không dịch): VN_shops/haravan/<shop>/meta.jsonl (+ labels.jsonl để chọn ảnh trải phẳng)
và VN_shops/canifa/meta.jsonl. Mỗi sản phẩm → 1 ảnh + 2 truy vấn:
  q_short = tên sản phẩm đã làm sạch (bỏ mã SKU, tên hãng, [khuyến mãi]) — giống người dùng gõ tìm kiếm
  q_long  = q_short + mô tả đã làm sạch (bỏ nhãn "Chất liệu:", "Mã sản phẩm: ..."), cắt 300 ký tự
Ảnh: ảnh trải phẳng (labels type=flat) nếu có, không thì ảnh đầu tiên; ghi lại img_type để báo cáo riêng.
Lọc: chỉ quần áo (tên có từ khoá loại đồ, bỏ phụ kiện/đồ lót); sản phẩm trùng q_short (thường là cùng mẫu khác màu, không phân biệt
được bằng chữ → chỉ giữ sản phẩm ĐẦU TIÊN mỗi tên, để truy vấn có đúng 1 đáp án). Bộ này CHỐT TRƯỚC khi chọn dữ liệu train và KHÔNG được dùng để train.
Chỉ dùng thư viện chuẩn.
"""
import argparse
import collections
import glob
import json
import os
import re

VN = "VN_shops"
GARMENT = re.compile(r"\b(áo|quần|đầm|váy|jumpsuit|yếm|blazer|vest|suit|polo|sơ mi|cardigan|hoodie|jacket|jeans)\b")
NOT_GARMENT = re.compile(r"cà vạt|dây lưng|thắt lưng|mặt dây|quần lót|boxer|brief|tất|vớ|giày|dép|túi|ví|mũ|nón|khăn|"
                         r"kính|khẩu trang|móc|nước hoa|hộp quà|set quà|combo|bộ \d+|tặng|trẻ em|bé trai|bé gái")
SKU = re.compile(r"\b(?=[\w-]*\d)(?=[\w-]*[A-Za-z])[A-Za-z0-9-]{4,}\b")
LABELS = re.compile(r"(tên sản phẩm|tên hàng hóa|mã rút gọn|mã sản phẩm|chất liệu|thành phần chất liệu vải|kiểu dáng|"
                    r"form dáng|thiết kế|mô tả sản phẩm|thông số kỹ thuật|nsx|màu sắc|size)\s*:", re.I)


def clean(text, brands=()):
    text = text.replace("\xa0", " ")
    text = re.sub(r"\[[^\]]*\]|#+", " ", text)
    for b in brands:
        text = re.sub(re.escape(b), " ", text, flags=re.I)
    text = SKU.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip(" .,-")


def long_query(short, desc, brands):
    desc = clean(LABELS.sub(". ", desc), brands)
    desc = re.sub(r"(\.\s*)+", ". ", desc).strip(" .")
    return f"{short}. {desc}"[:300]


def haravan(root):
    for meta in sorted(glob.glob(f"{root}/haravan/*/meta.jsonl")):
        shop = meta.split("/")[-2]
        flat = collections.defaultdict(list)
        if os.path.exists(f"{root}/haravan/{shop}/labels.jsonl"):
            for line in open(f"{root}/haravan/{shop}/labels.jsonl"):
                r = json.loads(line)
                if r["type"] == "flat":
                    flat[str(r["id"])].append(r["path"])
        brands = (shop.split(".")[0], shop)
        for line in open(meta):
            r = json.loads(line)
            imgs = sorted(glob.glob(f"{root}/haravan/{shop}/img/{r['id']}/*.jpg"),
                          key=lambda p: int(os.path.basename(p).split(".")[0]))
            if not imgs:
                continue
            f = flat[str(r["id"])]
            img, img_type = (sorted(f)[0], "flat") if f else (imgs[0], "first")
            yield dict(id=f"{shop}/{r['id']}", shop=shop, image=img, img_type=img_type, title=r["title"],
                       desc=r["description"] or "", brands=brands)


def canifa(root):
    for line in open(f"{root}/canifa/meta.jsonl"):
        r = json.loads(line)
        img = f"{root}/canifa/{r['files'][0]}"
        if os.path.exists(img):
            yield dict(id=f"canifa/{r['sku']}", shop="canifa.com", image=img, img_type="first", title=r["name"],
                       desc=r.get("caption") or "", brands=("canifa",))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=VN)
    p.add_argument("--out", default="results/siglip_vn/eval_vn.jsonl")
    a = p.parse_args()

    rows = []
    for r in list(haravan(a.root)) + list(canifa(a.root)):
        short = clean(r["title"], r["brands"])
        low = short.lower()
        if not GARMENT.search(low) or NOT_GARMENT.search(low) or len(low.split()) < 2:
            continue
        rows.append(dict(id=r["id"], shop=r["shop"], image=r["image"], img_type=r["img_type"],
                         q_short=short, q_long=long_query(short, r["desc"], r["brands"])))
    seen, kept = set(), []
    for r in rows:
        if r["q_short"].lower() not in seen:
            seen.add(r["q_short"].lower()); kept.append(r)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"quần áo: {len(rows)} sp, bỏ trùng tên → {len(kept)} sp → {a.out}")
    print(collections.Counter(r["shop"] for r in kept))
    print(collections.Counter(r["img_type"] for r in kept))


if __name__ == "__main__":
    main()
