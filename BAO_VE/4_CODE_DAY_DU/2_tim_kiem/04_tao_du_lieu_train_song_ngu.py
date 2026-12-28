"""Dữ liệu train SigLIP2 song ngữ (Anh + Việt). Ghi jsonl, mỗi dòng: {group, image, texts: [...], src}.
group = mã sản phẩm (các ảnh/dòng cùng group được coi là cùng một sản phẩm khi tính loss → không thành cặp âm sai).

  hm   : HM_caption/*.parquet (tomytjandra/h-and-m-fashion-caption, 20.491 ảnh H&M + mô tả tiếng Anh), ghép lại với
         articles.csv qua detail_desc (~87% khớp) để có mã sản phẩm + thuộc tính. Ảnh lưu lại HM_caption/img/<i>.jpg (cạnh
         dài 768). group = product_code (các màu của cùng mẫu chung group). Chỉ giữ quần áo người lớn (TYPE_VI).
         Giữ 5% group làm hm_val (kiểm tra tiếng Anh có bị giảm không). Mô tả tiếng Việt thêm sau bằng translate_mt.py (en2vi).
  vn   : VN_shops/haravan_train/<shop>/ (shop VN KHÔNG có trong bộ đánh giá), tối đa 3 ảnh/sp; texts = tên đã làm sạch,
         tên + mô tả. --val_shop: 1 shop tách riêng làm bộ chọn epoch (định dạng giống eval_vn.jsonl), bộ đánh giá chính
         results/siglip_vn/eval_vn.jsonl chỉ dùng ở bước cuối.
"""
import argparse
import glob
import io
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from make_vn_retrieval_eval import GARMENT, NOT_GARMENT, clean, long_query  # noqa: E402

# Câu tiếng Việt cho H&M: dịch máy câu chữ thường không dấu câu của bản HF rất tệ ("solid black jersey top" → "áo đen rắn
# hàng đầu"), nên câu NGẮN tiếng Việt sinh theo mẫu từ thuộc tính có cấu trúc trong articles.csv (loại đồ, giới tính, màu,
# hoạ tiết) — giống cách shop VN đặt tên ("Áo thun nữ màu đen"); chỉ phần mô tả dài (detail_desc gốc, có dấu câu) là dịch máy.
TYPE_VI = {"Dress": "đầm", "Sweater": "áo len", "Trousers": "quần dài", "Blouse": "áo kiểu", "Top": "áo", "Jacket": "áo khoác",
           "Skirt": "chân váy", "T-shirt": "áo thun", "Vest top": "áo hai dây", "Shirt": "áo sơ mi", "Shorts": "quần short",
           "Hoodie": "áo hoodie", "Cardigan": "áo cardigan", "Blazer": "áo blazer", "Coat": "áo khoác dài",
           "Jumpsuit/Playsuit": "jumpsuit", "Polo shirt": "áo polo", "Dungarees": "quần yếm", "Outdoor Waistcoat": "áo gile",
           "Tailored Waistcoat": "áo gile", "Outdoor trousers": "quần dài", "Garment Set": "bộ quần áo"}
COLOUR_VI = {"black": "đen", "white": "trắng", "off white": "trắng kem", "beige": "be", "grey": "xám", "blue": "xanh dương",
             "red": "đỏ", "pink": "hồng", "green": "xanh lá", "yellow": "vàng", "orange": "cam", "brown": "nâu",
             "turquoise": "xanh ngọc", "purple": "tím", "gold": "vàng ánh kim", "silver": "bạc", "greenish khaki": "xanh rêu",
             "yellowish brown": "nâu vàng", "greyish beige": "be xám", "bronze/copper": "màu đồng"}
PATTERN_VI = {"Stripe": "kẻ sọc", "Check": "kẻ caro", "Dot": "chấm bi", "All over pattern": "hoạ tiết", "Denim": "denim",
              "Lace": "ren", "Front print": "in hình", "Placement print": "in hình", "Embroidery": "thêu",
              "Sequin": "đính sequin", "Jacquard": "jacquard", "Melange": "melange"}


def colour_vi(c):
    c = c.lower()
    mod, _, base = c.partition(" ") if c.split(" ")[0] in ("light", "dark", "other") else ("", "", c)
    if base not in COLOUR_VI:
        return ""
    v = COLOUR_VI[base]
    return "xanh đậm" if c == "dark blue" else v + {"light": " nhạt", "dark": " đậm"}.get(mod, "")


def gender_vi(a):
    if a["index_name"] == "Menswear" or (a["index_name"] == "Sport" and "Men" in a["section_name"]):
        return "nam"
    return "nữ" if a["index_group_name"] in ("Ladieswear", "Divided", "Sport") else ""


def short_vi(a):
    parts = [TYPE_VI[a["product_type_name"]], gender_vi(a), PATTERN_VI.get(a["graphical_appearance_name"], "")]
    col = colour_vi(a["colour_group_name"])
    return " ".join(x for x in parts if x) + (f" màu {col}" if col else "")


def short_en(text):  # "solid black jersey top with narrow straps" → "solid black jersey top" (giống truy vấn ngắn)
    return re.split(r"\b(?:with|in|made|that|which|and)\b|,", text, maxsplit=1)[0].strip()


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", s.lower())).strip()


def hm(out_dir):
    import csv
    import pyarrow.parquet as pq
    from PIL import Image
    by_desc = {}
    for a in csv.DictReader(open(f"{out_dir}/articles/articles.csv")):  # giải nén từ articles.csv.zip
        by_desc.setdefault(norm(a["detail_desc"]), []).append(a)
    os.makedirs(f"{out_dir}/img", exist_ok=True)
    i = 0
    for f in sorted(glob.glob(f"{out_dir}/*.parquet")):
        t = pq.read_table(f)
        for text, img in zip(t.column("text").to_pylist(), t.column("image").to_pylist()):
            i += 1
            w = text.split()  # bản HF = "<hoạ tiết> <màu> <detail_desc>" viết thường, bỏ dấu câu
            arts = next((by_desc[norm(" ".join(w[k:]))] for k in (2, 3, 4) if norm(" ".join(w[k:])) in by_desc), None)
            if not arts:
                continue
            a = next((x for x in arts if x["colour_group_name"].lower() in text[:40]), arts[0])
            if a["product_type_name"] not in TYPE_VI or a["index_group_name"] == "Baby/Children":
                continue  # chỉ quần áo người lớn (bộ đánh giá bỏ đồ trẻ em, phụ kiện, đồ lót, đồ bơi)
            path = f"{out_dir}/img/{i}.jpg"
            if not os.path.exists(path):
                im = Image.open(io.BytesIO(img["bytes"])).convert("RGB")
                im.thumbnail((768, 768))
                im.save(path, quality=92)
            yield dict(group="hm/" + a["product_code"], image=path, en_long=text, en_short=short_en(text),
                       vi_short=short_vi(a), vi_desc=a["detail_desc"].strip())  # vi_desc: translate_mt.py en2vi thay


def vn(root):
    for meta in sorted(glob.glob(f"{root}/*/meta.jsonl")):
        shop = meta.split("/")[-2]
        brands = (shop.split(".")[0], shop)
        for line in open(meta):
            r = json.loads(line)
            short = clean(r["title"] or "", brands)
            low = short.lower()
            if not GARMENT.search(low) or NOT_GARMENT.search(low) or len(low.split()) < 2:
                continue
            imgs = sorted(glob.glob(f"{root}/{shop}/img/{r['id']}/*.jpg"))
            if imgs:
                yield shop, dict(group=f"{shop}/{r['id']}", images=imgs, short=short,
                                 long=long_query(short, r["description"] or "", brands))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hm", default="HM_caption")
    p.add_argument("--vn", default="VN_shops/haravan_train")
    p.add_argument("--val_shop", required=True)
    p.add_argument("--eval", default="results/siglip_vn/eval_vn.jsonl")
    p.add_argument("--out", default="train_data/siglip")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows = list(hm(a.hm))
    groups = sorted({r["group"] for r in rows})
    val_g = set(random.Random(0).sample(groups, len(groups) // 20))
    with open(f"{a.out}/hm.jsonl", "w") as f, open(f"{a.out}/hm_val.jsonl", "w") as fv:
        seen = set()
        for k, r in enumerate(rows):
            if r["group"] in val_g:  # bộ val tiếng Anh: 1 ảnh/group, định dạng giống eval_vn (q_short/q_long)
                if r["group"] not in seen:
                    seen.add(r["group"])
                    fv.write(json.dumps(dict(id=f"hm/{k}", image=r["image"], img_type="flat",
                                             q_short=r["en_short"], q_long=r["en_long"])) + "\n")
            else:
                f.write(json.dumps(r) + "\n")
    print("hm:", len(rows) - sum(r["group"] in val_g for r in rows), "train,", len(seen), "val")

    ev_names = {json.loads(l)["q_short"].lower() for l in open(a.eval)}  # tên trùng hệt truy vấn đánh giá → bỏ khỏi train
    n = v = 0
    with open(f"{a.out}/vn.jsonl", "w") as f, open(f"{a.out}/vn_val.jsonl", "w") as fv:
        seen = set()
        for shop, r in vn(a.vn):
            if shop == a.val_shop:  # 1 ảnh đầu/sp, bỏ trùng tên như eval_vn
                if r["short"].lower() not in seen:
                    seen.add(r["short"].lower()); v += 1
                    fv.write(json.dumps(dict(id=r["group"], image=r["images"][0], img_type="first",
                                             q_short=r["short"], q_long=r["long"]), ensure_ascii=False) + "\n")
                continue
            if r["short"].lower() in ev_names:
                continue
            for im in r["images"]:
                n += 1
                f.write(json.dumps(dict(group=r["group"], image=im, texts=[r["short"], r["long"]]), ensure_ascii=False) + "\n")
    print("vn:", n, "ảnh train,", v, f"sp val ({a.val_shop})")


if __name__ == "__main__":
    main()
