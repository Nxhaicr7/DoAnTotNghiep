"""Đo câu hỏi nối tiếp về giá: lượt 1 cho chatbot tra giỏ hàng hoặc tìm sản phẩm, lượt 2 hỏi giá/tổng tiền. Đáp án tính từ dữ liệu.

  ~/miniconda3/envs/idvision/bin/python scripts/chatbot_eval/followup_prices.py [--repeat 3] [--out FILE.json]
  CHATBOT_DIR=... để đo một bản chatbot khác. Cần search-service, gateway + catalog-service, Redis.
Đạt = câu trả lời nêu đúng số tiền đáp án và không nêu số tiền nào ngoài dữ liệu đã cấp.
"""
import argparse
import json
import time

from eval_chatbot import A, CATALOG, TestClient, cart_totals, money_values, set_cart

CARTS = [[("1033853", 1), ("1062111367", 3)], [("5072782", 2), ("1064705888", 4)], [("1069255285", 2), ("1033853", 5), ("5072782", 1)]]
OPEN = ["Trong giỏ hàng của tôi đang có gì?", "Xem giúp mình giỏ hàng"]
CART_Q = {"Món đắt nhất trong đó giá bao nhiêu?": max, "Món rẻ nhất trong giỏ giá bao nhiêu?": min, "Tổng tiền giỏ hàng là bao nhiêu?": None}
SEARCH = ["Tìm áo sơ mi nam dưới 800k", "Tìm chân váy nữ dưới 1 triệu", "Tìm quần jean nam", "Gợi ý áo khoác nữ"]
SEARCH_Q = {"Món rẻ nhất trong đó giá bao nhiêu?": min, "Cái đắt nhất trong mấy món đó giá bao nhiêu?": max}

# Bộ giữ riêng: viết sau khi đã chốt bản sửa, không dùng để chỉnh câu lệnh
HELD_OUT = dict(
    CARTS=[[("2730457", 2), ("1070143301", 3)], [("3959610", 1), ("5269752", 6)], [("1168906", 4), ("4192954", 2)]],
    OPEN=["mình đã bỏ gì vào giỏ rồi nhỉ", "Check giỏ hàng hộ mình với"],
    CART_Q={"cái mắc nhất bao nhiêu tiền vậy": max, "thế món nào rẻ nhất, giá sao?": min, "vậy thanh toán hết thì hết bao nhiêu?": None},
    SEARCH=["shop có áo polo nam không", "cho mình xem váy ngắn màu đen", "áo len nữ tầm 500k đến 1 triệu", "quần short nam mặc hè"],
    SEARCH_Q={"trong mấy cái này cái nào rẻ nhất, bao nhiêu tiền?": min, "thế cái mắc nhất giá sao": max})


def price(pid):
    return CATALOG[pid]["price_vnd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.held_out:
        globals().update(HELD_OUT)
    client, rows = TestClient(A.app), []

    def talk(cart, first, second, expected):
        set_cart(cart)
        sid = f"followup-{time.time()}"
        r1, r2 = (client.post("/chat", json=dict(session_id=sid, message=m)).json() for m in (first, second))
        client.delete(f"/chat/{sid}")
        want = expected(r1)
        ids = {i for r in (r1, r2) for c in r["tool_calls"] for i in c["result_ids"] if i in CATALOG}
        known = [price(i) for i in ids] + cart_totals(cart) + money_values(first)  # được nhắc lại số tiền khách nói
        said = money_values(r2["answer"])
        ok = want in said and all(v in known for v in said)
        rows.append(dict(kind="cart" if cart else "search", turns=[first, second], want=want, said=said, ok=ok,
                         tools=[c["name"] for c in r2["tool_calls"]], first=r1["answer"], answer=r2["answer"]))
        print("OK  " if ok else "SAI ", second, "| đúng", want, "| nêu", said, "|", rows[-1]["tools"], flush=True)

    for _ in range(args.repeat):
        for n, items in enumerate(CARTS):
            cart = [dict(product_id=i, quantity=q, size="M") for i, q in items]
            for question, pick in CART_Q.items():
                want = pick(price(i) for i, _ in items) if pick else cart_totals(cart)[-1]
                talk(cart, OPEN[n % 2], question, lambda r1, want=want: want)
        for first in SEARCH:
            for question, pick in SEARCH_Q.items():  # "trong đó" = các thẻ sản phẩm vừa hiện
                talk([], first, question, lambda r1, pick=pick: pick([price(i) for i in r1["product_ids"]] or [0]))
    for kind in ("cart", "search"):
        k = [r for r in rows if r["kind"] == kind]
        print(f"{kind}: đạt {sum(r['ok'] for r in k)}/{len(k)}")
    if args.out:
        json.dump(rows, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
