"""Crawl shop Việt Nam dùng nền tảng Haravan/Shopify qua /collections/all/products.json (phân trang).
Lưu meta.jsonl (tên, loại, tag, mô tả tiếng Việt đã bỏ HTML, biến thể size/giá, danh sách ảnh) + tải tối đa N ảnh/sản phẩm
→ <out>/<domain>/img/<id>/<k>.jpg. Chạy lại thì bỏ qua sản phẩm đã tải xong.
Đã kiểm (12/10): aristino.com, torano.vn, biluxury.vn (nam, có ảnh trải phẳng + người mẫu Việt); nemshop.vn (nữ, một số
có ảnh trải phẳng); marcfashion.vn, chicland.vn, dottie.vn (nữ, gần như chỉ ảnh người mẫu → dùng làm ảnh người/đánh giá).
Chạy (thư mục gốc repo):  python3 scripts/data/crawl_haravan.py --out VN_shops/haravan aristino.com torano.vn ...
"""
import argparse, html, json, os, re, time
from concurrent.futures import ThreadPoolExecutor

import requests

S = requests.Session(); S.headers["User-Agent"] = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/140 Safari/537.36"


def get(url):
    for k in range(4):
        try:
            r = S.get(url, timeout=30)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    return None


def text(h):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h or ""))).strip()


def fetch_imgs(p, d, max_img):
    if os.path.exists(f"{d}/done"):
        return
    os.makedirs(d, exist_ok=True)
    for k, im in enumerate(p["images"][:max_img]):
        u = im if im.startswith("http") else "https:" + im
        r = get(u)
        if r is not None and len(r.content) > 5000:
            open(f"{d}/{k}.jpg", "wb").write(r.content)
    open(f"{d}/done", "w").close()


def crawl(domain, out, max_img, workers):
    o = f"{out}/{domain}"; os.makedirs(o, exist_ok=True)
    prods, page = [], 1
    while True:
        r = get(f"https://{domain}/collections/all/products.json?limit=250&page={page}")
        if r is None:
            break
        ps = r.json().get("products", [])
        if not ps:
            break
        for p in ps:
            prods.append(dict(id=p["id"], handle=p.get("handle"), title=p.get("title"), product_type=p.get("product_type"),
                              vendor=p.get("vendor"), tags=p.get("tags"), description=text(p.get("body_html")),
                              url=f"https://{domain}/products/{p.get('handle')}",
                              variants=[dict(title=v.get("title"), price=v.get("price"), compare_at=v.get("compare_at_price"),
                                             option1=v.get("option1"), option2=v.get("option2"), option3=v.get("option3"))
                                        for v in p.get("variants", [])],
                              options=[dict(name=x.get("name"), values=x.get("values")) for x in p.get("options", [])],
                              images=[(im.get("src") if isinstance(im, dict) else im) for im in p.get("images", [])]))
        print(domain, "trang", page, "tổng", len(prods), flush=True)
        page += 1
        time.sleep(0.5)
    with open(f"{o}/meta.jsonl", "w") as f:
        for p in prods:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda p: fetch_imgs(p, f"{o}/img/{p['id']}", max_img), prods))
    print(domain, "xong", len(prods), "sản phẩm", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_img", type=int, default=12)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("domains", nargs="+")
    a = ap.parse_args()
    for d in a.domains:
        crawl(d, a.out, a.max_img, a.workers)
