"""Thăm dò nhanh trang bán quần áo: mở trang danh mục bằng trình duyệt tự động, lấy 2 link sản phẩm, tải các ảnh lớn của
mỗi sản phẩm, ghép thành 1 ảnh tổng hợp/site để xem bằng mắt: có ảnh trải phẳng không, người mẫu châu Á không, độ phân giải.
Chạy: .venv_crawl/bin/python probe_sites.py  → probe/<site>.jpg + probe/summary.json
"""
import io, json, os, re, sys

import requests
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

SITES = {  # tên: (trang danh mục, regex link sản phẩm)
    "uniqlo_vn_women": ("https://www.uniqlo.com/vn/vi/women", r"/vn/vi/products/E?\d+"),
    "uniqlo_vn_men": ("https://www.uniqlo.com/vn/vi/men", r"/vn/vi/products/E?\d+"),
    "musinsa": ("https://www.musinsa.com/category/001", r"/products/\d+"),
    "wconcept": ("https://display.wconcept.co.kr/rn/women", r"/product/\d+|/Product/\d+"),
    "urban_revivo": ("https://www.urban-revivo.com/", r"/products?/[\w-]+"),
    "ivymoda": ("https://ivymoda.com/danh-muc/hang-nu-moi-ve", r"/sanpham/[\w-]+"),
    "owen": ("https://owen.vn/", r"owen\.vn/[\w-]+-\w*\d+[\w-]*\.html|/products/[\w-]+"),
    "aristino": ("https://aristino.com/", r"/products/[\w-]+|aristino\.com/[\w-]+-\w+\d+"),
    "elise": ("https://elise.vn/", r"elise\.vn/[\w-]+\.html|/products/[\w-]+"),
    "nem": ("https://nemfashion.vn/", r"/products/[\w-]+|nemfashion\.vn/[\w-]+\.html"),
    "routine": ("https://routine.vn/", r"routine\.vn/[\w-]+-\d+\.html|/products/[\w-]+"),
    "lovebonito": ("https://www.lovebonito.com/sg/shop/new-arrivals", r"/sg/[\w-]+-[a-z0-9]+$"),
    "massimodutti": ("https://www.massimodutti.com/vn/", r"-c?p\d+\.html|-l\d+\?pelement"),
    "zara_vn": ("https://www.zara.com/vn/vi/woman-blazers-l1055.html", r"-p\d+\.html"),
}
os.makedirs("probe", exist_ok=True)
summary = {}
only = sys.argv[1:] or list(SITES)
with sync_playwright() as p:
    br = p.chromium.launch()
    ctx = br.new_context(user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140 Safari/537.36",
                         viewport={"width": 1400, "height": 1000}, locale="vi-VN")
    for name in only:
        url, rx = SITES[name]
        rec = {"listing": url}
        try:
            pg = ctx.new_page(); pg.goto(url, timeout=45000, wait_until="domcontentloaded"); pg.wait_for_timeout(5000)
            for _ in range(4):
                pg.mouse.wheel(0, 3000); pg.wait_for_timeout(1200)
            links = [h for h in pg.eval_on_selector_all("a[href]", "es => es.map(e => e.href)") if re.search(rx, h)]
            links = list(dict.fromkeys(links))
            rec["n_links"] = len(links); rec["sample_links"] = links[:3]
            prods = []
            for link in links[:2]:
                pg.goto(link, timeout=45000, wait_until="domcontentloaded"); pg.wait_for_timeout(5000)
                for _ in range(3):
                    pg.mouse.wheel(0, 1500); pg.wait_for_timeout(800)
                imgs = pg.eval_on_selector_all("img", """es => es.map(e => ({src: e.currentSrc || e.src, w: e.naturalWidth, h: e.naturalHeight}))""")
                big = [i for i in imgs if i["w"] >= 500 and i["h"] >= 500 and i["src"].startswith("http")]
                big = list({i["src"]: i for i in big}.values())[:10]
                prods.append({"url": link, "title": pg.title()[:80], "images": big})
            rec["products"] = prods
            pg.close()
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        # ghép ảnh tổng hợp
        tiles = []
        for pr in rec.get("products", []):
            for im in pr["images"]:
                try:
                    r = requests.get(im["src"], timeout=20, headers={"User-Agent": "Mozilla/5.0", "Referer": url})
                    tiles.append((Image.open(io.BytesIO(r.content)).convert("RGB"), f"{im['w']}x{im['h']}"))
                except Exception:
                    pass
        if tiles:
            W, H = 180, 240
            sheet = Image.new("RGB", (W * min(len(tiles), 10), (H + 14) * ((len(tiles) + 9) // 10)), "white")
            d = ImageDraw.Draw(sheet)
            for k, (t, lab) in enumerate(tiles):
                t.thumbnail((W, H)); x, y = (k % 10) * W, (k // 10) * (H + 14)
                sheet.paste(t, (x, y + 14)); d.text((x + 2, y), lab, fill="black")
            sheet.save(f"probe/{name}.jpg", quality=85)
        rec["n_images_downloaded"] = len(tiles)
        summary[name] = rec
        print(name, rec.get("n_links"), rec.get("n_images_downloaded"), rec.get("error", ""), flush=True)
    br.close()
old = json.load(open("probe/summary.json")) if os.path.exists("probe/summary.json") else {}
old.update(summary)
json.dump(old, open("probe/summary.json", "w"), indent=1, ensure_ascii=False)
