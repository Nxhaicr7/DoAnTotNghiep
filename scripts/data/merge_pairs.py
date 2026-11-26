"""Gộp pairs_final.jsonl của mọi nguồn đã crawl → pairs_final_all.jsonl (thêm `source`, `norm_cat` = upper/lower/dress/other).
Nhóm crawl "dress_skirt" (29CM, Musinsa) lẫn chân váy + đầm → tách: chân váy → lower, đầm → dress (sửa 2026-10-18; trước đó gộp hết vào dress
nên chân váy bị mask cả người).
Thêm (2026-10-21, cho ft2): `sub` của lower = skirt | shorts | pants, `sleeve` của upper = short | long | sleeveless | None (không rõ) — lấy từ
tên/danh mục sản phẩm (29CM small_name, Musinsa category_path, tên Aristino…); dùng để lọc cặp áo cộc mà tay bị che, quần dài mà lộ ống chân
(select_balanced.py) và để cổng so model tách chân váy/quần. 29CM "한복/드레스" (hanbok) → other (không đưa đồ truyền thống, mục 25).
Chạy (thư mục gốc repo):  python3 scripts/data/merge_pairs.py"""
import collections, glob, json, re

ROOTS = ["Asia_shops/musinsa", "Asia_shops/29cm"] + sorted(glob.glob("VN_shops/haravan/*"))
ITEMS_29CM = {str(x["id"]): x for x in map(json.loads, open("Asia_shops/29cm/items.jsonl"))}
SUB_29CM = {k: x.get("sub") for k, x in ITEMS_29CM.items()}  # skirt | dress (nhóm dress_skirt)
MUSINSA_PATH = {}
for l in open("Asia_shops/musinsa/meta.jsonl"):
    x = json.loads(l)
    try:  # category_path bị lưu sai mã (UTF-8 đọc thành latin-1)
        MUSINSA_PATH[str(x["goodsNo"])] = x.get("category_path", "").encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        MUSINSA_PATH[str(x["goodsNo"])] = x.get("category_path", "")
SKIRT = re.compile(r"skirt|스커트|skort|스코트", re.I)
DRESS = re.compile(r"dress|원피스|one-?pi?e?ce|\bops\b|드레스", re.I)
SHORTS = re.compile(r"숏팬츠|쇼트|숏 팬츠|반바지|하프|버뮤다|short|sooc", re.I)
# Thứ tự ưu tiên: TÊN sản phẩm trước danh mục (kiểm mắt 21/10: 29CM xếp cả áo "LONG SLEEVE" vào "반소매 티셔츠"); "니트/knit" không suy ra
# dài tay (nhiều áo len cộc, gile len).
SLEEVE = [("sleeveless", re.compile(r"슬리브리스|민소매|나시|베스트|뷔스티에|홀터|조끼|sleeveless|tank ?top|vest|bustier|halter|ba lỗ|gile", re.I)),
          ("long", re.compile(r"긴소매|긴팔|dài tay|long ?sleeve", re.I)),
          ("short", re.compile(r"반소매|반팔|ngắn tay|cộc tay|short ?sleeve|half ?sleeve", re.I)),
          ("long", re.compile(r"후디|후드|스웨트|맨투맨|카디건|터틀넥|cardigan|hood|sweat|áo len|áo nỉ|áo khoác|blazer|măng tô|suit", re.I))]

# Kiểm mắt catalog web 18/11: bộ ghép tự động đã chọn nhầm ảnh cận chi tiết hoặc ảnh nhiều món cho 12 sản phẩm Biluxury.
# Ba ảnh trong assets/catalog_fixes là ảnh đơn dẫn xuất từ ảnh crawl nhiều màu; các ảnh còn lại là file crawl gốc.
CATALOG_IMAGE_OVERRIDES = {
    ("biluxury.vn", "1050182974"): "VN_shops/haravan/biluxury.vn/img/1050182974/0.jpg",
    ("biluxury.vn", "1064395767"): "VN_shops/haravan/biluxury.vn/img/1064395767/0.jpg",
    ("biluxury.vn", "1066211418"): "VN_shops/haravan/biluxury.vn/img/1066211418/0.jpg",
    ("biluxury.vn", "1067052657"): "VN_shops/haravan/biluxury.vn/img/1067052657/0.jpg",
    ("biluxury.vn", "1068859519"): "assets/catalog_fixes/1068859519.png",
    ("biluxury.vn", "1069383705"): "VN_shops/haravan/biluxury.vn/img/1069383705/0.jpg",
    ("biluxury.vn", "1070143301"): "assets/catalog_fixes/1070143301.png",
    ("biluxury.vn", "1070188359"): "VN_shops/haravan/biluxury.vn/img/1070188359/0.jpg",
    ("biluxury.vn", "1073512631"): "VN_shops/haravan/biluxury.vn/img/1073512631/10.jpg",
    ("biluxury.vn", "1074241719"): "VN_shops/haravan/biluxury.vn/img/1074241719/0.jpg",
    ("biluxury.vn", "1074242371"): "VN_shops/haravan/biluxury.vn/img/1074242371/2.jpg",
    ("biluxury.vn", "1075043459"): "assets/catalog_fixes/1075043459.png",
}

# Một số danh mục crawl Biluxury không chứa từ khoá loại đồ nên norm() xếp nhầm vào other/upper.
CATALOG_CATEGORY_OVERRIDES = {
    ("biluxury.vn", "1069335345"): "upper",
    ("biluxury.vn", "1071634655"): "upper",
    ("biluxury.vn", "1071636784"): "lower",
    ("biluxury.vn", "1076930908"): "other",  # bộ áo + quần, không gửi sang virtual try-on
}


def dress_or_skirt(r, source):
    if source == "29cm" and SUB_29CM.get(str(r["id"])) in ("skirt", "dress"):
        return "lower" if SUB_29CM[str(r["id"])] == "skirt" else "dress"
    path = MUSINSA_PATH.get(str(r["id"]), "") if source == "musinsa" else ""
    if "스커트" in path: return "lower"
    if "원피스" in path: return "dress"
    return "lower" if SKIRT.search(r.get("name", "")) and not DRESS.search(r.get("name", "")) else "dress"


def norm(r, source):
    if r["cat"] == "dress_skirt":
        return dress_or_skirt(r, source)
    if r["cat"] in ("upper", "lower"):
        return r["cat"]
    c = str(r["cat"]).lower()
    if re.search("quần|short|chân váy", c): return "lower"
    if re.search("váy|đầm", c): return "dress"
    if re.search("áo|suit|set|vest", c): return "upper"
    return "other"  # bộ đồ nhiều món, phụ kiện → bỏ khi train


def text(r, source):
    extra = (ITEMS_29CM.get(str(r["id"]), {}).get("small_name") or "") if source == "29cm" else MUSINSA_PATH.get(str(r["id"]), "") if source == "musinsa" else ""
    return f"{r.get('name', '')} {r['cat']} {extra}"


def detail(r, source):
    t = text(r, source)
    if r["norm_cat"] == "lower":
        is_skirt = (source == "29cm" and SUB_29CM.get(str(r["id"])) == "skirt") or "스커트" in t or "chân váy" in t.lower() or bool(SKIRT.search(t))
        return dict(sub="skirt" if is_skirt else "shorts" if SHORTS.search(t) else "pants")
    if r["norm_cat"] == "upper":
        name = r.get("name") or ""
        return dict(sleeve=next((k for k, rx in SLEEVE if rx.search(name)), None) or next((k for k, rx in SLEEVE if rx.search(t)), None))
    return {}


rows = []
for root in ROOTS:
    try:
        for l in open(f"{root}/pairs_final.jsonl"):
            r = json.loads(l); r["source"] = root.split("/")[-1]
            key = (r["source"], str(r["id"]))
            r["cloth"] = CATALOG_IMAGE_OVERRIDES.get(key, r["cloth"])
            r["norm_cat"] = CATALOG_CATEGORY_OVERRIDES.get(key, norm(r, r["source"]))
            if r["source"] == "29cm" and "한복" in (ITEMS_29CM.get(str(r["id"]), {}).get("small_name") or ""):
                r["norm_cat"] = "other"
            r.update(detail(r, r["source"])); rows.append(r)
    except FileNotFoundError:
        pass
with open("data/pairs_final_all.jsonl", "w") as o:
    for r in rows: o.write(json.dumps(r, ensure_ascii=False) + "\n")
g = lambda r: {"M": "nam", "F": "nữ"}.get(r["gender"], "không rõ")
print(len(rows)); print(sorted(collections.Counter((r["norm_cat"], g(r)) for r in rows).items(), key=lambda x: -x[1]))
print(collections.Counter(r["source"] for r in rows).most_common())
print(sorted(collections.Counter((r["norm_cat"], r.get("sub") or r.get("sleeve") or "?") for r in rows if r["norm_cat"] in ("upper", "lower")).items()))
