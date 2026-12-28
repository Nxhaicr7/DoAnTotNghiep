"""Crawl Musinsa (Hàn Quốc) — ảnh sản phẩm (trải phẳng/ghost) + ảnh người mẫu, nam & nữ, cho áo / quần / váy-đầm.

Bước A (danh sách): API https://api.musinsa.com/api2/dp/v2/plp/goods (sắp theo bán chạy) cho từng giới (M/F) × danh mục
  001 상의 (áo) · 003 바지 (quần) · 100 원피스/스커트 (đầm/chân váy). Lưu items.jsonl (gộp trùng goodsNo — đồ unisex).
Bước B (chi tiết): mở trang sản phẩm, đọc "goodsImages" + ảnh đại diện + đường dẫn danh mục, tải tối đa N ảnh ở bề ngang
  1024 px (dạng thumbnails/...?w=1024 của CDN msscdn) → img/<goodsNo>/<k>.jpg; ghi meta.jsonl. Chạy lại thì bỏ qua phần đã có.
Phân loại ảnh trải phẳng / người mặc làm ở bước sau (classify_worn_flat.py).

Chạy (thư mục gốc repo):  python3 scripts/data/crawl_musinsa.py --out Asia_shops/musinsa --per 2500
"""
import argparse, json, os, re, time, random
from concurrent.futures import ThreadPoolExecutor

import requests

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140 Safari/537.36"
CATS = {"001": "upper", "003": "lower", "100": "dress_skirt"}
S = requests.Session(); S.headers["User-Agent"] = UA


def get(url, **kw):
    for k in range(4):
        try:
            r = S.get(url, timeout=25, **kw)
            if r.status_code == 200:
                return r
            if r.status_code in (403, 404):
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1) + random.random())
    return None


def listing(out, per):
    path = f"{out}/items.jsonl"
    seen = set()
    if os.path.exists(path):
        seen = {json.loads(l)["goodsNo"] for l in open(path)}
    f = open(path, "a")
    for gf in ["M", "F"]:
        for cat, cname in CATS.items():
            got, page = 0, 1
            url = f"https://api.musinsa.com/api2/dp/v2/plp/goods?gf={gf}&sortCode=POPULAR&category={cat}&size=60&caller=CATEGORY&page=1"
            while url and got < per:
                r = get(url)
                if r is None:
                    break
                d = r.json()["data"]
                for it in d["list"]:
                    got += 1
                    if it["goodsNo"] in seen or it.get("isSoldOut"):
                        continue
                    seen.add(it["goodsNo"])
                    f.write(json.dumps(dict(goodsNo=it["goodsNo"], name=it["goodsName"], brand=it["brand"], brandName=it["brandName"],
                                            gender=it.get("displayGenderText"), gf=gf, cat=cname, cat_code=cat,
                                            price=it.get("finalPrice"), normalPrice=it.get("normalPrice"),
                                            review=it.get("reviewCount"), url=it["goodsLinkUrl"]), ensure_ascii=False) + "\n")
                url = d["pagination"].get("nextPageUrl") if d["pagination"].get("hasNext") else None
                page += 1
                time.sleep(0.3)
            print(f"listing gf={gf} cat={cat}: {got} mục", flush=True)
    f.close()


def detail(it, out, max_img):
    gno = it["goodsNo"]
    d = f"{out}/img/{gno}"
    if os.path.exists(f"{d}/done"):
        return None
    r = get(it["url"])
    if r is None:
        return dict(goodsNo=gno, error="page")
    html = r.text
    m = re.search(r'"goodsImages":\[(.*?)\]', html)
    imgs = re.findall(r'"imageUrl":"([^"]+)"', m.group(1)) if m else []
    th = re.search(r'"thumbnailImageUrl":"([^"]+)"', html)
    if th:
        imgs = [th.group(1)] + [x for x in imgs if x != th.group(1)]
    catp = re.search(r'"baseCategoryFullPath":"([^"]*)"', html)
    os.makedirs(d, exist_ok=True)
    saved = []
    for k, u in enumerate(imgs[:max_img]):
        big = re.sub(r"_(500|60|125|big)\.(jpg|png|gif)$", r"_big.\2", u)
        rr = get(f"https://image.msscdn.net/thumbnails{big}?w=1024")
        if rr is None or len(rr.content) < 5000:
            continue
        open(f"{d}/{k}.jpg", "wb").write(rr.content)
        saved.append(dict(k=k, src=big))
    open(f"{d}/done", "w").close()
    rec = dict(it, category_path=(catp.group(1).encode().decode("unicode_escape") if catp else None), images=saved)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=2500, help="số sản phẩm lấy theo mỗi (giới × danh mục)")
    ap.add_argument("--max_img", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip_listing", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not a.skip_listing:
        listing(a.out, a.per)
    items = [json.loads(l) for l in open(f"{a.out}/items.jsonl")]
    print("tổng sản phẩm:", len(items), flush=True)
    mf = open(f"{a.out}/meta.jsonl", "a")
    n = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for rec in ex.map(lambda it: detail(it, a.out, a.max_img), items):
            if rec:
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n"); mf.flush()
            n += 1
            if n % 200 == 0:
                print(f"chi tiết: {n}/{len(items)}", flush=True)
    print("xong", flush=True)


if __name__ == "__main__":
    main()
