"""Tải ảnh sản phẩm Canifa (đồ Việt, người mẫu Việt) từ danh sách có sẵn qa994/canifa-captions trên HF.

Mỗi sản phẩm có ~3 ảnh, lẫn ảnh trải phẳng và ảnh người mẫu mặc chính món đó → sau này tách ra thành cặp
(ảnh đồ, ảnh người) bằng bộ nhận dạng dáng người. Chỉ giữ đồ người lớn; loại đồ suy ra từ tên sản phẩm.
Bản quyền ảnh thuộc Canifa — chỉ dùng cho đồ án phi thương mại, ghi nguồn.

    python3 get_canifa.py   # -> DoAnTotNghiep/VN_shops/canifa/<loại>/<sku>_<k>.webp + meta.jsonl
"""
import argparse
import csv
import io
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CSV_URL = "https://huggingface.co/datasets/qa994/canifa-captions/resolve/main/canifa_captions_final.csv"
# Thứ tự quan trọng: "chân váy" phải xét trước "váy"
PREFIX = [("chân váy", "lower"), ("quần", "lower"), ("váy", "dress"), ("đầm", "dress"), ("áo", "upper")]


def category(name):
    n = name.lower()
    for p, c in PREFIX:
        if n.startswith(p):
            return c
    return None  # bộ quần áo, combo, phụ kiện... → bỏ


def fetch(url, dst):
    if os.path.exists(dst):
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        with open(dst, "wb") as f:
            f.write(data)
        return True
    except Exception as e:
        print("lỗi", url, e, flush=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../../VN_shops/canifa")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    with urllib.request.urlopen(CSV_URL, timeout=60) as r:
        rows = list(csv.DictReader(io.StringIO(r.read().decode("utf-8"))))
    jobs, meta = [], []
    for x in rows:
        cat = category(x["product_name"])
        if x["gender_category"] not in ("nu", "nam") or cat is None:
            continue
        os.makedirs(os.path.join(args.out, cat), exist_ok=True)
        files = []
        for k in (1, 2, 3):
            url = x[f"image_{k}_url"]
            if url:
                files.append(f"{cat}/{x['sku']}_{k}.webp")
                jobs.append((url, os.path.join(args.out, files[-1])))
        meta.append({"sku": x["sku"], "category": cat, "gender": x["gender_category"], "name": x["product_name"],
                     "shop_category": x["category1_name_vi"], "url": x["product_url"], "caption": x["caption"],
                     "files": files})
    with open(os.path.join(args.out, "meta.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in meta)
    print(f"{len(meta)} sản phẩm, {len(jobs)} ảnh", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        ok = sum(ex.map(lambda j: fetch(*j), jobs))
    print(f"Xong: {ok}/{len(jobs)} ảnh -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
