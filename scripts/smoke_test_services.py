"""Kiểm tra nhanh 3 service AI đang chạy (dành cho người tích hợp backend). Chỉ cần thư viện `requests`.

  python scripts/smoke_test_services.py                       # cả 3 service ở localhost
  python scripts/smoke_test_services.py --only search,chat    # chỉ một số service
  TRYON_URL / SEARCH_URL / CHAT_URL để đổi địa chỉ (mặc định http://localhost:8001 / 8002 / 8003).
Mỗi kiểm tra in PASS/FAIL; mã thoát 0 nếu mọi kiểm tra PASS. Chatbot gọi OpenAI thật (~1 lượt chat, < 0,001 USD).
"""
import argparse
import os
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(HERE, "..", "ai-services", "tryon-service", "samples")
URL = {"tryon": os.environ.get("TRYON_URL", "http://localhost:8001"),
       "search": os.environ.get("SEARCH_URL", "http://localhost:8002"),
       "chat": os.environ.get("CHAT_URL", "http://localhost:8003")}
results = []


def check(name, fn):
    t = time.time()
    try:
        msg = fn() or ""
        results.append(True)
        print(f"PASS  {name}  ({time.time() - t:.2f}s) {msg}")
    except Exception as e:  # in lỗi rồi chạy tiếp các kiểm tra khác
        results.append(False)
        print(f"FAIL  {name}  ({time.time() - t:.2f}s) {type(e).__name__}: {e}")


def expect(r, code):
    assert r.status_code == code, f"HTTP {r.status_code} (cần {code}): {r.text[:200]}"
    return r


def files():
    return {"person": open(os.path.join(SAMPLES, "person.jpg"), "rb"), "cloth": open(os.path.join(SAMPLES, "cloth.jpg"), "rb")}


def tryon():
    u = URL["tryon"]
    check("tryon /health", lambda: expect(requests.get(f"{u}/health", timeout=10), 200) and None)

    def ok():
        r = expect(requests.post(f"{u}/tryon", files=files(), data={"product_type": "SHIRT"}, timeout=120), 200)
        assert r.headers["content-type"] == "image/jpeg" and len(r.content) > 10_000, "không phải ảnh jpeg"
        return f"X-Tryon-Seconds={r.headers.get('X-Tryon-Seconds')}"
    check("tryon POST /tryon áo → 200 ảnh", ok)
    check("tryon product_type=DRESS → 400", lambda: expect(
        requests.post(f"{u}/tryon", files=files(), data={"product_type": "DRESS"}, timeout=30), 400) and None)


def search():
    u = URL["search"]
    state = {}

    def health():
        d = expect(requests.get(f"{u}/health", timeout=10), 200).json()
        return f"{d['products']} sp, {d['model_version']}"

    def text():
        d = expect(requests.post(f"{u}/search/text", json={"query": "áo sơ mi trắng nam", "k": 5, "product_type": "SHIRT", "gender": "MEN"},
                                 timeout=30), 200).json()
        assert len(d["results"]) == 5, d
        state["pid"] = d["results"][0]["product_id"]
        return f"top-1 {state['pid']}"

    def image():
        r = requests.post(f"{u}/search/image", files={"image": open(os.path.join(SAMPLES, "cloth.jpg"), "rb")},
                          data={"k": 5}, timeout=30)
        return f"{len(expect(r, 200).json()['results'])} kết quả"

    def rec(kind):
        d = expect(requests.get(f"{u}/recommend/{kind}/{state['pid']}", params={"k": 5}, timeout=30), 200).json()
        assert d["results"], "rỗng"
        return f"{len(d['results'])} kết quả"

    check("search /health", health)
    check("search POST /search/text", text)
    check("search POST /search/image", image)
    check("search GET /recommend/similar", lambda: rec("similar"))
    check("search GET /recommend/compatible", lambda: rec("compatible"))
    check("search id không tồn tại → 404", lambda: expect(
        requests.get(f"{u}/recommend/similar/khong-co-id", timeout=10), 404) and None)


def chat():
    u = URL["chat"]
    sid = f"smoke-{int(time.time())}"
    check("chat /health", lambda: str(expect(requests.get(f"{u}/health", timeout=10), 200).json()))

    def turn():
        d = expect(requests.post(f"{u}/chat", json={"session_id": sid, "message": "tìm áo sơ mi trắng nam dưới 1 triệu"},
                                 timeout=60), 200).json()
        assert d["answer"] and d["tool_calls"], d
        return f"{len(d['product_ids'])} thẻ sp, {d['seconds']}s"
    check("chat POST /chat", turn)
    check("chat message rỗng → 400", lambda: expect(
        requests.post(f"{u}/chat", json={"session_id": sid, "message": "  "}, timeout=10), 400) and None)
    check("chat DELETE /chat/{id}", lambda: expect(requests.delete(f"{u}/chat/{sid}", timeout=10), 200) and None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="tryon,search,chat")
    for name in p.parse_args().only.split(","):
        {"tryon": tryon, "search": search, "chat": chat}[name.strip()]()
    print(f"\n{sum(results)}/{len(results)} PASS")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
