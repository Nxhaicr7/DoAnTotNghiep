"""Crawl 29CM (Hàn Quốc, thời trang nữ thanh lịch/quiet luxury, người mẫu châu Á, nhiều ảnh trải phẳng 1500×2000) — áo / quần / váy-đầm nữ.

Bước A (danh sách): POST display-bff-api.29cm.co.kr/api/v1/listing/items theo từng danh mục nhỏ (smallId), sắp RECOMMENDED,
  tối đa --per mục/danh mục (API cho khoảng 60+ trang × 50). Lưu items.jsonl (itemId, tên, brand, giá, cat, sub...).
Bước B (chi tiết): GET bff-api.29cm.co.kr/api/v5/product-detail/<id> → itemImages (đường dẫn tương đối của img.29cm.co.kr),
  tải tối đa --max_img ảnh gốc → img/<id>/<k>.jpg; ghi meta.jsonl (cùng khoá `id`/`cat`/`title`/`brandName` như crawl_musinsa
  để classify_worn_flat.py dùng được). Chạy lại thì bỏ qua phần đã có.
Phân loại trải phẳng / người mặc làm ở bước sau (classify_worn_flat.py → filter_pairs.py → classify_siglip.py → apply_siglip_filter.py).

Chạy (thư mục gốc repo):  python3 scripts/data/crawl_29cm.py --out Asia_shops/29cm --per 1500
"""
import argparse, io, json, os, random, time
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

MAX_SIDE = 1280

H = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/140 Safari/537.36",
     "Origin": "https://www.29cm.co.kr", "Referer": "https://www.29cm.co.kr/"}
LIST = "https://display-bff-api.29cm.co.kr/api/v1/listing/items?colorchipVariant=control"
DETAIL = "https://bff-api.29cm.co.kr/api/v5/product-detail/{}"
IMG = "https://img.29cm.co.kr"
# (middleId, smallId, tên, cat) — chỉ nữ, đồ mặc hằng ngày; bỏ đồ ngủ/thể thao/đồ lót/trẻ em/đồ nước ngoài
SMALL = ([(268103100, s, "tops", "upper") for s in (101, 102, 103, 104, 106, 107, 108, 109, 105)]
         + [(268105100, s, "knit", "upper") for s in (103, 106, 107, 110, 102, 104)]
         + [(268106100, s, "pants", "lower") for s in (102, 104, 106, 107, 108, 101, 110, 111, 103)]
         + [(268107100, s, "skirt", "dress_skirt") for s in (101, 102, 103, 104)]
         + [(268104100, s, "dress", "dress_skirt") for s in (101, 102, 103, 104)])
SMALL = [(m, m // 1000 * 1000 + s, n, c) for m, s, n, c in SMALL]  # smallId = 268103000 + 101 → 268103101


def req(method, url, **kw):
    for k in range(4):
        try:
            r = requests.request(method, url, headers=H, timeout=30, **kw)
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
    seen = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    f = open(path, "a")
    for mid, sid, sname, cat in SMALL:
        got = 0
        for page in range(1, 200):
            if got >= per:
                break
            r = req("POST", LIST, json={"pageType": "CATEGORY_PLP", "sortType": "RECOMMENDED", "pageRequest": {"page": page, "size": 50},
                                        "facets": {"categoryFacetInputs": [{"largeId": 268100100, "middleId": mid, "smallId": sid}]}})
            items = r.json()["data"]["list"] if r is not None else []
            if not items:
                break
            for it in items:
                ev = it.get("itemEvent", {}).get("eventProperties", {}); info = it.get("itemInfo", {})
                got += 1
                if it.get("itemType") != "PRODUCT" or it["itemId"] in seen or info.get("isSoldOut"):
                    continue
                seen.add(it["itemId"])
                f.write(json.dumps(dict(id=it["itemId"], title=info.get("productName"), brandName=info.get("brandName"), cat=cat,
                                        sub=sname, small_id=sid, small_name=ev.get("smallCategoryName"), gf="F", price=info.get("displayPrice"),
                                        reviews=info.get("reviewCount"), url=it["itemUrl"]["webLink"].split("?")[0]), ensure_ascii=False) + "\n")
            time.sleep(0.3)
        print(f"listing {sname}/{sid}: {got} mục", flush=True)
    f.close()


def detail(it, out, max_img):
    d = f"{out}/img/{it['id']}"
    if os.path.exists(f"{d}/done"):
        return None
    r = req("GET", DETAIL.format(it["id"]))
    if r is None:
        return dict(it, error="detail")
    data = r.json().get("data", {})
    paths = [x["imageUrl"] for x in data.get("itemImages", []) if x.get("imageUrl")]
    os.makedirs(d, exist_ok=True)
    saved = []
    for k, p in enumerate(paths[:max_img]):
        rr = req("GET", IMG + p)
        if rr is None or len(rr.content) < 5000:
            continue
        im = Image.open(io.BytesIO(rr.content)).convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))  # ảnh gốc 1500×2000 → cạnh dài 1280 cho nhẹ ổ (train ở 1024×768)
        im.save(f"{d}/{k}.jpg", quality=88)
        saved.append(dict(k=k, src=p))
    open(f"{d}/done", "w").close()
    return dict(it, images=saved, desc_gender=data.get("genderAttr"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=1500, help="số mục tối đa cho mỗi danh mục nhỏ")
    ap.add_argument("--max_img", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    listing(a.out, a.per)
    items = [json.loads(l) for l in open(f"{a.out}/items.jsonl")]
    done = {json.loads(l)["id"] for l in open(f"{a.out}/meta.jsonl")} if os.path.exists(f"{a.out}/meta.jsonl") else set()
    mf = open(f"{a.out}/meta.jsonl", "a")
    todo = [i for i in items if i["id"] not in done]
    with ThreadPoolExecutor(a.workers) as ex:
        for n, r in enumerate(ex.map(lambda i: detail(i, a.out, a.max_img), todo)):
            if r is not None and "error" not in r:
                mf.write(json.dumps(r, ensure_ascii=False) + "\n"); mf.flush()
            if n % 200 == 0:
                print(f"chi tiết {n}/{len(todo)}", flush=True)
    print("xong", len(items), "mục")
