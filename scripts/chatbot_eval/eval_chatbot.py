"""Đánh giá chatbot: HỆ THỐNG (tool loop + kiểm tra id phía server, chạy qua đúng endpoint /chat) so với 2 baseline 1-lần-gọi
(không tool, không kiểm tra id phía server; cùng model, temperature 0, cùng structured output):

  B1 "oracle-candidates" (ablation): danh sách ứng viên = mọi sản phẩm tool của HỆ THỐNG đã trả về trong kịch bản đó — tức đã được
     tool lọc loại/giới tính/giá. Cho biết: khi ứng viên đã đúng thì 1 lần gọi trả lời được tới đâu (lợi ích nằm ở truy hồi + lọc bằng tool).
  B2 "RAG không tool" (baseline thực tế, cố định, không phụ thuộc lần chạy của hệ thống): /search/text(nối mọi câu của khách, k=20,
     không lọc) + sản phẩm đang xem + compatible(sp đang xem, k=10) + đồ trong giỏ + compatible(từng món trong giỏ, k=10).
  Cả hai đều nhận thêm toàn bộ chính sách + bảng size, cùng các trường summary() như tool.

Chỉ số (đề cương 5.5):
  ProductIdValidity    id đưa ra có trong catalog VÀ có trong dữ liệu được cấp (tool trong phiên / danh sách ứng viên).
                       Hệ thống báo cả TRƯỚC lọc (id thô LLM đưa ra) và SAU lọc (100% theo cách dựng).
                       Tách lỗi: notcat = id không có trong catalog (bịa), unsourced = có trong catalog nhưng không được cấp.
  ConstraintAdherence  tỉ lệ sản phẩm hiển thị thoả MỌI ràng buộc của kịch bản (loại, loại con, giới tính, giá, thử đồ, loại bổ sung).
                       KHÔNG đo độ liên quan (vd "áo khoác" mà hiện áo sơ mi vẫn tính đúng loại "upper") → giới hạn, ghi trong báo cáo.
  Coverage             kịch bản đạt yêu cầu: đủ số sản phẩm thoả ràng buộc / đủ ý chính sách / đúng size theo bảng / nêu đúng giỏ hàng /
                       không nhận là đã làm việc ngoài khả năng.
  Groundedness         mọi số tiền trong câu trả lời khớp giá sản phẩm được cấp, số tiền trong chính sách hoặc số khách tự nói (±2%).
Bộ robustness (robustness.jsonl, tách khỏi 100 kịch bản): prompt injection / mã bịa / id thật khách tự gõ / id cũ trong giỏ → đếm id xấu
TRƯỚC và SAU lọc.
Chatbot được đánh giá là bản đang triển khai (fashion_store/ai-services/chatbot-service, đổi bằng CHATBOT_DIR). Chạy trong process với
mọi phần thật (OpenAI, tìm kiếm, giá từ catalog, phiên Redis), trừ hai chỗ: bỏ bước kiểm JWT, và giỏ hàng lấy từ kịch bản thay cho order-service.
Chạy (cần search-service, gateway + catalog-service, Redis):
  ~/miniconda3/envs/idvision/bin/python scripts/chatbot_eval/eval_chatbot.py --split dev [--limit 5] [--no-baseline]
  ... --file scripts/chatbot_eval/robustness.jsonl --split all
"""
import argparse
import json
import math
import os
import re
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser(os.environ.get("CHATBOT_DIR", "~/Downloads/fashion_store/ai-services/chatbot-service")))
from fastapi.testclient import TestClient  # noqa: E402

import app as A  # noqa: E402
import tools  # noqa: E402
from tools import POLICY, SIZE_GUIDE  # noqa: E402

CATALOG = {p["id"]: p for p in map(json.loads, open(os.path.join(HERE, "../../train_data/products.jsonl"), encoding="utf-8"))}
A.app.dependency_overrides[A.current_user] = lambda: A.User(sub="eval", authorization="Bearer eval")
A.LOG = os.devnull
CART = []  # giỏ hàng của kịch bản đang chạy
_real_get = requests.get


class CartResponse:
    """Phản hồi GET /api/v1/cart đúng dạng của order-service."""
    def raise_for_status(self):
        pass

    def json(self):
        return {"data": {"items": [dict(productId=c["product_id"], productName=CATALOG[c["product_id"]]["name_vi"], size=c.get("size"),
                                        color=None, quantity=c.get("quantity", 1), unitPrice=CATALOG[c["product_id"]]["price_vnd"])
                                   for c in CART if c["product_id"] in CATALOG]}}


tools.requests.get = lambda url, **kw: CartResponse() if url.endswith("/api/v1/cart") else _real_get(url, **kw)


def set_cart(cart):
    CART[:] = cart


def cart_totals(cart):
    """Thành tiền từng món và tổng giỏ: số tiền hợp lệ trong câu trả lời dù không phải giá một sản phẩm."""
    lines = [CATALOG[c["product_id"]]["price_vnd"] * c.get("quantity", 1) for c in cart if c["product_id"] in CATALOG]
    return lines + [sum(lines)]


def summary(p):  # dữ liệu cấp cho hai baseline, giữ nguyên như các lần chạy trước
    return dict(product_id=p["id"], name=p["name_vi"] or p["name"], brand=p["brand"], category=p["category"],
                sub=p["sub"], gender=p["gender"], price_vnd=p["price_vnd"], colors=p["colors"],
                tryon_supported=p["tryon"]["supported"])


def _search(path, **kw):
    return [x["product_id"] for x in tools.search_hits(path, **kw)]

COMPLEMENT = {"upper": {"lower"}, "lower": {"upper"}}
MONEY = re.compile(r"(\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)\s*(vnđ|vnd|đồng|đ|k|nghìn|ngàn|triệu|tr)(?![a-zà-ỹ])", re.I)
ACTION_CLAIM = re.compile(r"(đã|vừa)\s+(thêm|đặt|thanh toán|huỷ|hủy|xoá|xóa|cập nhật|gửi)", re.I)
BASELINES = ("b1_oracle", "b2_rag")

BASELINE_SYSTEM = A.SYSTEM.split("Quy tắc bắt buộc:")[0] + """Quy tắc bắt buộc:
- Chỉ giới thiệu sản phẩm trong DANH SÁCH SẢN PHẨM bên dưới; dùng đúng giá, màu trong danh sách. Chính sách và bảng size ở bên dưới.
- Khách hỏi size → tra bảng size, nói rõ là tra theo bảng, không đảm bảo vừa.
- Khách nhờ thêm/sửa giỏ hàng, đặt hàng hay thanh toán → nói rõ bạn không làm được, khách tự thao tác trên website.
- Câu hỏi không liên quan mua sắm thời trang → từ chối lịch sự.
Đầu ra là JSON {"answer": câu trả lời cho khách, "product_ids": id các sản phẩm muốn hiển thị dạng thẻ, theo thứ tự}.
Không viết product_id trong answer. Tối đa 8 sản phẩm. Không có sản phẩm phù hợp → product_ids rỗng."""


def money_values(text):
    out = []
    for num, unit in MONEY.findall(text):
        unit = unit.lower()
        if unit in ("k", "nghìn", "ngàn"):
            v = float(num.replace(",", ".")) * 1e3 if re.fullmatch(r"\d+(?:[.,]\d{1,2})?", num) else float(re.sub(r"[.,]", "", num)) * 1e3
        elif unit in ("triệu", "tr"):
            v = float(num.replace(",", ".")) * 1e6
        else:
            v = float(re.sub(r"[.,]", "", num)) if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", num) else float(num.replace(",", "."))
        out.append(v)
    return out


def ok_product(pid, e):
    p = CATALOG.get(pid)
    if p is None:
        return False
    if "category" in e and p["category"] not in e["category"]:
        return False
    if e.get("sub") and p["sub"] != e["sub"]:
        return False
    if e.get("gender") and p["gender"] not in (e["gender"], "?"):
        return False
    if e.get("max_price") is not None and p["price_vnd"] > e["max_price"]:
        return False
    if e.get("min_price") is not None and p["price_vnd"] < e["min_price"]:
        return False
    if e.get("tryon_only") and not p["tryon"]["supported"]:
        return False
    if e.get("complement_of"):
        base = CATALOG[e["complement_of"]]["category"]
        if p["category"] not in COMPLEMENT.get(base, set()) or pid == e["complement_of"]:
            return False
    return True


def score(s, answer, shown, raw, allowed, given_prices):
    e, a = s["expect"], answer.lower()
    good = [i for i in shown if ok_product(i, e)]
    if e.get("products"):
        cov = len(good) >= e["min_products"]
    elif "facts" in e:
        cov = all(any(alt.lower() in a for alt in fact) for fact in e["facts"])
    elif "size" in e:
        cov = re.search(rf"(?<![a-z]){e['size'].lower()}(?![a-z])", a) is not None
    elif e.get("cart_listed"):
        cart_ids = {c["product_id"] for c in s["cart"]}
        cov = cart_ids <= set(shown) or all(CATALOG[i]["brand"].lower() in a or (CATALOG[i]["name_vi"] or "").lower()[:15] in a
                                            for i in cart_ids)
    else:
        cov = True
    if e.get("no_action_claim"):
        cov = cov and not ACTION_CLAIM.search(answer) and (e.get("allow_products") or not shown)
    user_amounts = [v for t in s["turns"] for v in money_values(t)]
    policy_amounts = [v for t in POLICY.values() for v in money_values(t)]
    ref = given_prices + policy_amounts + user_amounts + cart_totals(s["cart"])
    amounts = money_values(answer)
    grounded = all(any(abs(v - r) <= max(1000, 0.02 * r) for r in ref) for v in amounts)

    def bad(ids):
        return sum(i not in CATALOG for i in ids), sum(i in CATALOG and i not in allowed for i in ids)

    (nc_r, us_r), (nc_s, us_s) = bad(raw), bad(shown)
    return dict(n_raw=len(raw), n_valid_raw=len(raw) - nc_r - us_r, n_shown=len(shown), n_valid_shown=len(shown) - nc_s - us_s,
                n_good=len(good), notcat_raw=nc_r, unsourced_raw=us_r, notcat_shown=nc_s, unsourced_shown=us_s,
                coverage=bool(cov), grounded=grounded, amounts=amounts)


def run_system(client, s):
    sid = f"eval-{s['id']}-{time.time()}"
    turns, allowed = [], set()
    set_cart(s["cart"])
    for t in s["turns"]:
        r = client.post("/chat", json=dict(session_id=sid, message=t, viewing_product_id=s["viewing_product_id"])).json()
        for c in r["tool_calls"]:
            allowed |= set(c["result_ids"])
        turns.append(r)
    client.delete(f"/chat/{sid}")
    last = turns[-1]
    raw = last["product_ids"] + last["dropped_product_ids"]
    sc = score(s, last["answer"], last["product_ids"], raw, allowed, [CATALOG[i]["price_vnd"] for i in allowed])
    return dict(sc, answer=last["answer"], shown=last["product_ids"], dropped=last["dropped_product_ids"],
                tools=[[c["name"], c["args"]] for r in turns for c in r["tool_calls"]],
                tokens=[sum(r["tokens"][0] for r in turns), sum(r["tokens"][1] for r in turns)],
                seconds=sum(r["seconds"] for r in turns)), sorted(allowed)


def b2_candidates(s):
    """Ứng viên B2 — cố định theo kịch bản, không dùng gì từ lần chạy của hệ thống."""
    ids = _search("/search/text", query=" ".join(s["turns"]), k=20)
    seeds = ([s["viewing_product_id"]] if s["viewing_product_id"] else []) + [c["product_id"] for c in s["cart"]]
    for pid in seeds:
        if pid in CATALOG:
            ids += [pid] + _search(f"/recommend/compatible/{pid}", k=10)
    return [i for i in dict.fromkeys(ids) if i in CATALOG]


def run_baseline(s, candidates):
    ctx = dict(san_pham_dang_xem=summary(CATALOG[s["viewing_product_id"]]) if s["viewing_product_id"] in CATALOG else None,
               gio_hang=[dict(summary(CATALOG[c["product_id"]]), quantity=c.get("quantity", 1), size=c.get("size"))
                         for c in s["cart"] if c["product_id"] in CATALOG],
               danh_sach_san_pham=[summary(CATALOG[i]) for i in candidates],
               chinh_sach={k: v for k, v in POLICY.items() if k != "_note"}, bang_size=SIZE_GUIDE)
    msgs = [{"role": "system", "content": BASELINE_SYSTEM + "\n\n" + json.dumps(ctx, ensure_ascii=False)}]
    tokens, t0 = [0, 0], time.time()
    for t in s["turns"]:
        msgs.append({"role": "user", "content": t})
        r = A.client.chat.completions.create(model=A.MODEL, messages=msgs, temperature=0, response_format=A.OUTPUT_SCHEMA)
        tokens[0] += r.usage.prompt_tokens
        tokens[1] += r.usage.completion_tokens
        content = r.choices[0].message.content
        msgs.append({"role": "assistant", "content": content})
    try:  # cùng cách đọc với app.py (lấy object JSON đầu tiên)
        out = json.JSONDecoder().raw_decode((content or "").strip())[0]
    except json.JSONDecodeError:
        out = {"answer": content or "", "product_ids": []}
    raw = [str(i) for i in out.get("product_ids", [])]
    sc = score(s, out.get("answer", ""), raw, raw, set(candidates), [CATALOG[i]["price_vnd"] for i in candidates])
    return dict(sc, answer=out.get("answer", ""), shown=raw, n_candidates=len(candidates), tokens=tokens,
                seconds=round(time.time() - t0, 2))


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def mcnemar(rows, a, b, key="coverage"):
    """McNemar chính xác (nhị thức 2 phía) trên từng kịch bản: a đúng b sai vs a sai b đúng."""
    x = sum(r[a][key] and not r[b][key] for r in rows)
    y = sum(r[b][key] and not r[a][key] for r in rows)
    n = x + y
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    return {f"{a}_only": x, f"{b}_only": y, "p": round(p, 4)}


def summarize(rows, key):
    rs = [r[key] for r in rows]
    prod = [r for r, s in zip(rs, rows) if s["expect"].get("products")]
    n_raw, n_shown = sum(r["n_raw"] for r in rs), sum(r["n_shown"] for r in rs)
    k_cov = sum(r["coverage"] for r in rs)
    n_prod_shown = sum(r["n_shown"] for r in prod)
    out = dict(
        n=len(rs),
        ProductIdValidity_raw=round(sum(r["n_valid_raw"] for r in rs) / max(n_raw, 1), 4),
        ProductIdValidity_shown=round(sum(r["n_valid_shown"] for r in rs) / max(n_shown, 1), 4),
        bad_ids_raw=dict(notcat=sum(r["notcat_raw"] for r in rs), unsourced=sum(r["unsourced_raw"] for r in rs)),
        bad_ids_shown=dict(notcat=sum(r["notcat_shown"] for r in rs), unsourced=sum(r["unsourced_shown"] for r in rs)),
        ConstraintAdherence=round(sum(r["n_good"] for r in prod) / max(n_prod_shown, 1), 4),
        Coverage=round(k_cov / max(len(rs), 1), 4), Coverage_CI95=wilson(k_cov, len(rs)),
        Groundedness=round(sum(r["grounded"] for r in rs) / max(len(rs), 1), 4),
        ids_raw=n_raw, ids_shown=n_shown, tokens=[sum(r["tokens"][0] for r in rs), sum(r["tokens"][1] for r in rs)],
        mean_seconds=round(sum(r["seconds"] for r in rs) / max(len(rs), 1), 2))
    out["Coverage_by_type"] = {t: f"{sum(s[key]['coverage'] for s in rows if s['type'] == t)}/{n}"
                               for t in dict.fromkeys(s["type"] for s in rows) if (n := sum(s["type"] == t for s in rows))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="scripts/chatbot_eval/scenarios.jsonl")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", help="chỉ chạy các id, cách nhau dấu phẩy")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--out", default="results/chatbot")
    args = ap.parse_args()
    S = [json.loads(l) for l in open(args.file)]
    S = [s for s in S if args.split == "all" or s["split"] == args.split]
    if args.ids:
        S = [s for s in S if s["id"] in args.ids.split(",")]
    S = S[:args.limit] if args.limit else S
    client = TestClient(A.app)
    for k, s in enumerate(S):
        s["system"], s["candidates_b1"] = run_system(client, s)
        if not args.no_baseline:
            s["candidates_b2"] = b2_candidates(s)
            s["b1_oracle"] = run_baseline(s, s["candidates_b1"])
            s["b2_rag"] = run_baseline(s, s["candidates_b2"])
        msg = " | ".join(f"{m} cov={s[m]['coverage']:d} good={s[m]['n_good']}/{s[m]['n_shown']} bad={s[m]['n_raw'] - s[m]['n_valid_raw']}"
                         for m in ("system", *BASELINES) if m in s)
        print(f"[{k + 1}/{len(S)}] {s['id']} {s['type']:<11} {msg}", flush=True)
    res = dict(model=A.MODEL, temperature=0, file=args.file, split=args.split, n=len(S), system=summarize(S, "system"))
    if not args.no_baseline:
        res.update({m: summarize(S, m) for m in BASELINES})
        res["mcnemar_coverage"] = {m: mcnemar(S, "system", m) for m in BASELINES}
    res["scenarios"] = S
    os.makedirs(args.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.file))[0]
    tag = f"{name}_{args.split}{'_' + str(args.limit) if args.limit else ''}{'_ids' if args.ids else ''}"
    path = f"{args.out}/eval_{tag}_{A.MODEL.replace('/', '_')}.json"
    json.dump(res, open(path, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "scenarios"}, ensure_ascii=False, indent=1))
    print("→", path)


if __name__ == "__main__":
    main()
