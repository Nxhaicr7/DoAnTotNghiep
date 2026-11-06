"""Crawl toàn bộ sản phẩm người lớn trên canifa.com (đồ Việt, người mẫu Việt; có cả ảnh trải phẳng lẫn ảnh mặc).

Danh sách sản phẩm lấy từ sitemap (robots.txt cho phép trang sản phẩm). Mỗi trang sản phẩm có sẵn link ảnh gốc
dạng <mã>-<mã màu>-<cỡ>-<số>.webp → gom ảnh theo MÀU để sau này ghép đúng món đồ với ảnh người mặc cùng màu.
Crawl chậm (ít luồng, có nghỉ). Bản quyền ảnh thuộc Canifa — chỉ dùng cho đồ án phi thương mại, ghi nguồn.

    python3 crawl_canifa.py   # -> DoAnTotNghiep/VN_shops/canifa_site/<upper|lower|dress>/... + meta.jsonl
"""
import argparse
import collections
import html
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SITEMAP = "https://canifa.com/sitemap_products.xml"
KIDS = re.compile(r"tre-em|be-gai|be-trai|so-sinh|baby|kid")
PREFIX = [("chan-vay", "lower"), ("quan-", "lower"), ("vay-", "dress"), ("dam-", "dress"), ("ao-", "upper")]
IMG = re.compile(r"https://[\w.]+/catalog/product/\w/\w/([\w-]+\.(?:webp|jpg|png))")
UA = {"User-Agent": "Mozilla/5.0"}


def get(url, timeout=60):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def category(slug):
    for p, c in PREFIX:
        if slug.startswith(p):
            return c
    return None  # bộ, pack, combo, phụ kiện... → bỏ


def crawl_product(url, out):
    slug = url.rstrip("/").rsplit("/", 1)[-1]
    cat = category(slug)
    page = get(url)
    if page is None:
        return None
    s = page.decode("utf-8", "ignore")
    sku = slug.split("-")[-2]  # VD ...-6bj25s003-sj935 → 6bj25s003
    m = re.search(r"<title>(.*?)</title>", s, re.S)
    by_color = collections.defaultdict(set)
    for full, fn in ((x.group(0), x.group(1)) for x in IMG.finditer(s)):
        if "/cache/" in full or not fn.lower().startswith(sku.lower() + "-"):
            continue  # bỏ ảnh thu nhỏ và ảnh của sản phẩm khác (gợi ý, đã xem...)
        by_color[fn.split("-")[1]].add((full, fn))
    files = {}
    for color, imgs in by_color.items():
        files[color] = []
        for full, fn in sorted(imgs, key=lambda x: x[1]):
            dst = os.path.join(out, cat, fn)
            if not os.path.exists(dst):
                data = get(full)
                if data is None:
                    continue
                with open(dst, "wb") as f:
                    f.write(data)
            files[color].append(f"{cat}/{fn}")
    time.sleep(0.5)
    return {"url": url, "sku": sku, "category": cat, "name": html.unescape(m.group(1).strip()) if m else "",
            "images_by_color": files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../../VN_shops/canifa_site")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    xml = get(SITEMAP).decode("utf-8")
    urls = [u for u in re.findall(r"<loc>([^<]+)</loc>", xml)
            if not KIDS.search(u) and category(u.rstrip("/").rsplit("/", 1)[-1])]
    for c in ("upper", "lower", "dress"):
        os.makedirs(os.path.join(args.out, c), exist_ok=True)
    print(f"{len(urls)} sản phẩm người lớn cần crawl", flush=True)
    n_img = 0
    with open(os.path.join(args.out, "meta.jsonl"), "w", encoding="utf-8") as meta, \
            ThreadPoolExecutor(args.workers) as ex:
        for k, rec in enumerate(ex.map(lambda u: crawl_product(u, args.out), urls), 1):
            if rec:
                meta.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_img += sum(len(v) for v in rec["images_by_color"].values())
            if k % 50 == 0:
                print(f"  {k}/{len(urls)} sản phẩm, {n_img} ảnh", flush=True)
    print(f"Xong: {n_img} ảnh -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
