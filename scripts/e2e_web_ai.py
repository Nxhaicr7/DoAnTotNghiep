"""Chạy thử 4 tính năng AI trên storefront thật (BFF :8083) và chụp màn hình.

Cần: stack docker của fashion_store + 3 service AI (8001–8003) + Vite storefront (:3000) đang chạy.
  ~/vton_bench/.venv_crawl/bin/python -I scripts/e2e_web_ai.py results/web_e2e_<ngày>
"""
import sys, time, pathlib
from playwright.sync_api import sync_playwright

OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SAMPLES = pathlib.Path.home() / "Downloads/fashion_store/ai-services/tryon-service/samples"
BASE = "http://localhost:8083"
PID = "1033853"
PANTS_PID = "1070143301"
SKIRT_PID = "2730457"
log = []
failures = []

def note(msg):
    print(msg, flush=True); log.append(msg)

def shot(page, name, full=False):
    page.screenshot(path=str(OUT / f"{name}.png"), full_page=full)
    note(f"[shot] {name}.png")

def step(name, fn, page):
    try:
        t = time.time(); fn(); note(f"[OK]   {name} ({time.time()-t:.1f}s)")
    except Exception as e:
        failures.append(name)
        note(f"[FAIL] {name}: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
        try: shot(page, f"FAIL_{name}")
        except Exception: pass

with sync_playwright() as p:
    b = p.chromium.launch()
    ctx = b.new_context(viewport={"width": 1366, "height": 900}, locale="vi-VN")
    page = ctx.new_page()
    event_state = {"suppress_expected_error": False}

    def console_error(message):
        if message.type == "error":
            if event_state["suppress_expected_error"]:
                note(f"[expected console] {message.text[:200]}")
                return
            failures.append("console")
            note(f"[console] {message.text[:200]}")

    def http_error(response):
        if "/api/" in response.url and response.status >= 400:
            if event_state["suppress_expected_error"]:
                note(f"[expected http {response.status}] {response.request.method} {response.url[:150]}")
                return
            failures.append("http")
            note(f"[http {response.status}] {response.request.method} {response.url[:150]}")

    page.on("console", console_error)
    page.on("response", http_error)

    def home():
        page.goto(BASE + "/", wait_until="networkidle"); shot(page, "01_home")

    def search_text():
        # Một ô tìm kiếm: /products gọi song song AI + tìm theo tên, catalog lọc danh sách id ứng viên
        with page.expect_response(lambda r: "/ai/search/text" in r.url and r.status == 200, timeout=20000), \
             page.expect_response(lambda r: "advance-search" in r.url and "ids=" in r.url and r.status == 200, timeout=20000):
            page.goto(BASE + "/products?q=" + "áo len cổ lọ màu kem", wait_until="networkidle")
        page.wait_for_selector("main a[href^='/products/']", timeout=20000)
        note("       " + page.get_by_text("Kết quả cho", exact=False).first.inner_text()[:120])
        shot(page, "02_search_text")

    def search_filter_sort():
        page.goto(BASE + "/products?q=" + "áo len cổ lọ màu kem" + "&maxPrice=1000000&sort=basePrice,asc", wait_until="networkidle")
        page.wait_for_selector("main a[href^='/products/']", timeout=20000)
        ids = [h.split("/products/")[1] for h in page.locator("main a[href^='/products/']").evaluate_all("els => els.map(e => e.getAttribute('href'))")]
        ids = list(dict.fromkeys(ids))
        prices = []
        for pid in ids:
            d = page.request.get(BASE + f"/api/v1/products/{pid}").json()["data"]
            prices.append(d["basePrice"])
        assert all(x <= 1000000 for x in prices), prices
        assert prices == sorted(prices), prices
        note(f"       lọc giá ≤ 1tr + sắp tăng dần: {len(prices)} sp, giá {prices[:5]}…")
        shot(page, "02b_search_filter_sort")

    def search_exact_name():
        name = page.request.get(BASE + f"/api/v1/products/{PID}").json()["data"]["name"]
        page.goto(BASE + "/products", wait_until="networkidle")
        page.get_by_placeholder("Tìm sản phẩm…").fill(name)
        with page.expect_response(lambda r: "advance-search" in r.url and "ids=" in r.url and r.status == 200, timeout=20000):
            page.get_by_placeholder("Tìm sản phẩm…").press("Enter")
        page.get_by_text("Đang tải dữ liệu").wait_for(state="hidden", timeout=20000)  # tránh đọc nhầm danh sách cũ khi đang tải
        page.wait_for_selector("main a[href^='/products/']", timeout=20000)
        first = page.locator("main a[href^='/products/']").first.get_attribute("href")
        assert first.endswith("/" + PID), (name, first)
        note(f"       gõ đúng tên «{name[:40]}» → sp đầu tiên đúng {PID}")
        shot(page, "02c_search_exact_name")

    def search_image():
        page.goto(BASE + "/products", wait_until="networkidle")
        with page.expect_response(lambda r: "/ai/search/image" in r.url and r.status == 200, timeout=20000):
            page.locator("label[title='Tìm bằng ảnh'] input[type=file]").first.set_input_files(str(SAMPLES / "cloth.jpg"))
        page.get_by_text("Sản phẩm giống ảnh của bạn", exact=False).first.wait_for(timeout=20000)
        page.wait_for_selector("main a[href^='/products/']", timeout=20000); page.wait_for_timeout(1000)
        assert "/products?image=" in page.url, page.url
        shot(page, "03_search_image")
        # chọn ảnh thứ hai ngay trên trang kết quả: lưới phải đổi theo ảnh mới (không giữ kết quả ảnh cũ)
        first_before = page.locator("main a[href^='/products/']").first.get_attribute("href")
        with page.expect_response(lambda r: "/ai/search/image" in r.url and r.status == 200, timeout=20000):
            page.locator("label[title='Tìm bằng ảnh'] input[type=file]").first.set_input_files(str(SAMPLES / "person.jpg"))
        page.wait_for_load_state("networkidle"); page.wait_for_timeout(1000)
        first_after = page.locator("main a[href^='/products/']").first.get_attribute("href")
        assert first_after != first_before, (first_before, first_after)
        note(f"       tìm ảnh lần 2: sp đầu đổi {first_before} → {first_after}")

    def old_search_redirect():
        page.goto(BASE + "/search?q=" + "quần âu nam", wait_until="networkidle")
        assert "/products?q=" in page.url, page.url

    def detail_recs():
        page.goto(BASE + f"/products/{PID}", wait_until="networkidle"); shot(page, "04_product_detail")
        for title in ("Sản phẩm tương tự", "Gợi ý phối cùng"):
            loc = page.get_by_text(title, exact=False).first
            loc.wait_for(timeout=15000); loc.scroll_into_view_if_needed(); page.wait_for_timeout(1200)
        page.get_by_text("Sản phẩm tương tự").first.scroll_into_view_if_needed(); page.wait_for_timeout(800)
        shot(page, "05_similar_compatible")

    def quick_search():
        page.goto(BASE + "/", wait_until="networkidle"); page.keyboard.press("Control+k")
        box = page.get_by_placeholder("Mô tả món đồ, vd: áo len cổ lọ màu kem...")
        with page.expect_response(lambda r: "/ai/search/text" in r.url and r.status == 200, timeout=15000):
            box.fill("quần jean nữ ống rộng")
        page.wait_for_timeout(1500); shot(page, "08_quick_search")

    def quick_search_fallback():
        page.goto(BASE + "/", wait_until="networkidle"); page.keyboard.press("Control+k")
        box = page.get_by_placeholder("Mô tả món đồ, vd: áo len cổ lọ màu kem...")
        pattern = "**/api/v1/ai/search/text"

        def abort_ai(route):
            route.abort()

        page.route(pattern, abort_ai)
        event_state["suppress_expected_error"] = True
        try:
            with page.expect_response(lambda r: "/api/v1/products" in r.url and "keyword=" in r.url, timeout=15000):
                box.fill("Áo Sơ Mi")
            page.get_by_text("Sản phẩm gợi ý", exact=False).wait_for(timeout=15000)
            page.wait_for_timeout(800); shot(page, "09_quick_search_fallback")
        finally:
            event_state["suppress_expected_error"] = False
            page.unroute(pattern, abort_ai)

    def logged_out_guards():
        page.goto(BASE + f"/products/{PID}", wait_until="networkidle")
        page.get_by_role("button", name="Thử đồ ảo").first.click()
        page.wait_for_url("**/realms/**", timeout=15000)  # chưa đăng nhập: thử đồ chuyển sang trang đăng nhập
        page.goto(BASE + f"/products/{PID}", wait_until="networkidle")
        page.get_by_role("button", name="Mở trợ lý phối đồ").click()
        assert page.get_by_role("region", name="Trợ lý phối đồ").get_by_placeholder("Nhập câu hỏi…").count() == 0
        shot(page, "10_chat_logged_out")

    def login():
        page.goto(BASE + "/login")
        page.wait_for_url("**/realms/**", timeout=20000)
        page.fill("#username", "customer@fashion.local"); page.fill("#password", "Customer@12345")
        page.click("#kc-login")
        page.wait_for_url(BASE + "/**", timeout=20000); page.wait_for_load_state("networkidle")
        note(f"       sau đăng nhập: {page.url}")

    def run_tryon(product_id, screenshot):
        page.goto(BASE + f"/products/{product_id}", wait_until="networkidle")
        page.get_by_role("button", name="Thử đồ ảo").first.click()
        dlg = page.get_by_role("dialog")
        dlg.locator("input[type=file]").set_input_files(str(SAMPLES / "person.jpg"))
        t = time.time()
        dlg.get_by_role("button", name="Thử ngay").click()
        dlg.get_by_text("Bấm vào ảnh của bạn để thử ảnh khác").wait_for(timeout=120000)
        note(f"       thử đồ trả ảnh sau {time.time()-t:.1f}s (tính từ lúc bấm)")
        page.wait_for_timeout(800); shot(page, screenshot)
        page.keyboard.press("Escape")

    def tryon_upper():
        run_tryon(PID, "11_tryon_upper")

    def tryon_pants():
        run_tryon(PANTS_PID, "12_tryon_pants")

    def tryon_skirt():
        run_tryon(SKIRT_PID, "13_tryon_skirt")

    def chat():
        page.goto(BASE + f"/products/{PID}", wait_until="networkidle")
        page.get_by_role("button", name="Mở trợ lý phối đồ").click()
        panel = page.get_by_role("region", name="Trợ lý phối đồ")
        before = panel.locator("a[href^='/products/']").count()
        panel.get_by_placeholder("Nhập câu hỏi…").fill("Mình là nam, tìm áo sơ mi đi làm dưới 800k, phối với quần gì?")
        t = time.time()
        panel.get_by_role("button", name="Gửi").click()
        page.wait_for_function(
            "([b]) => document.querySelectorAll('section[aria-label=\"Trợ lý phối đồ\"] a[href^=\"/products/\"]').length > b",
            arg=[before], timeout=90000)
        page.wait_for_timeout(1500)
        note(f"       chatbot trả lời sau {time.time()-t:.1f}s, thẻ sp: {panel.locator('a[href^=\"/products/\"]').count()}")
        shot(page, "14_chat")

    for name, fn in [("home", home), ("search_text", search_text), ("search_filter_sort", search_filter_sort),
                     ("search_exact_name", search_exact_name), ("search_image", search_image),
                     ("old_search_redirect", old_search_redirect),
                     ("detail_recs", detail_recs), ("quick_search", quick_search),
                     ("quick_search_fallback", quick_search_fallback), ("logged_out_guards", logged_out_guards),
                     ("login", login), ("tryon_upper", tryon_upper), ("tryon_pants", tryon_pants),
                     ("tryon_skirt", tryon_skirt), ("chat", chat)]:
        step(name, fn, page)
    b.close()

(OUT / "log.txt").write_text("\n".join(log), encoding="utf-8")
if failures:
    raise SystemExit(f"E2E thất bại: {', '.join(failures)}")
print(f"PASS: {len(log)} dòng log, không có lỗi console/HTTP", flush=True)
