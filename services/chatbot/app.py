"""API chatbot stylist (LLM + tool calling, kiểm tra product_id phía server) — đề cương mục 5.5.

Chạy (thư mục gốc repo, cần service tìm kiếm đang chạy ở SEARCH_URL):
  ~/miniconda3/envs/idvision/bin/python -m uvicorn services.chatbot.app:app --host 0.0.0.0 --port 8003
Cấu hình: file .env ở thư mục gốc repo (mẫu: .env.example; .env đè lên biến shell cùng tên):
  OPENAI_API_KEY (bắt buộc), OPENAI_BASE_URL (nếu dùng nhà cung cấp tương thích OpenAI),
  CHAT_MODEL (mặc định gpt-4.1-mini), SEARCH_URL (mặc định http://localhost:8002), CHAT_LOG (mặc định runs/chatbot/chat_log.jsonl).

POST /chat  JSON
  {"session_id": "abc", "message": "tìm áo sơ mi trắng nam dưới 800k",
   "cart": [{"product_id": "1056317851", "quantity": 1, "size": "M"}],   ← backend lấy từ phiên ĐÃ XÁC THỰC (tuỳ chọn)
   "viewing_product_id": "1033853"}                                      ← sản phẩm khách đang xem (tuỳ chọn)
→ 200 {"answer": "...", "product_ids": [...],          ← chỉ id do tool trả về TRONG PHIÊN này + có trong catalog
       "dropped_product_ids": [...],                    ← id LLM đưa ra nhưng bị server loại (để log/đánh giá)
       "tool_calls": [{"name": ..., "args": {...}, "result_ids": [...]}], "model": ..., "seconds": ..., "tokens": [vào, ra]}
  Backend PHẢI kiểm tra lại giá, tồn kho, trạng thái của product_ids trước khi dựng product card (đề cương 5.5).
  Chatbot KHÔNG sửa giỏ hàng, không đặt hàng/thanh toán (ngoài phạm vi).
→ 400 message rỗng; 503 khi OpenAI lỗi/quá hạn mức/mất mạng (timeout 30 s, thử lại 1 lần) → backend ẩn chatbot, báo khách thử lại sau.
DELETE /chat/{session_id} → xoá lịch sử phiên (phiên không hoạt động 2 giờ tự xoá).   GET /health
"""
import json
import os
import threading
import time

from services.envload import load_env

load_env()  # .env gốc repo (tools.py cũng tự nạp)

from fastapi import FastAPI, HTTPException  # noqa: E402
from openai import APIError, OpenAI  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from services.chatbot.tools import CATALOG, TOOL_SCHEMAS, run_tool, summary

MODEL = os.environ.get("CHAT_MODEL", "gpt-4.1-mini")
LOG = os.environ.get("CHAT_LOG", "runs/chatbot/chat_log.jsonl")
MAX_TOOL_ROUNDS = 3
MAX_PRODUCTS = 8
HISTORY_TURNS = 6
SESSION_TTL = 2 * 3600  # phiên không hoạt động quá 2 giờ → xoá khỏi RAM

SYSTEM = """Bạn là trợ lý phối đồ (stylist) của một website bán quần áo. Trả lời bằng tiếng Việt, ngắn gọn, thân thiện.
Quy tắc bắt buộc:
- Chỉ giới thiệu sản phẩm lấy từ kết quả tool trong cuộc trò chuyện này. Không bịa sản phẩm, giá, màu, size, chính sách.
- Khách hỏi tìm/gợi ý sản phẩm → gọi search_products (query tiếng Việt ngắn kiểu tên sản phẩm; loại đồ, giới tính, khoảng giá đưa vào
  tham số lọc; "dưới 500k" = max_price 500000). Khách hỏi phối đồ với một sản phẩm cụ thể → get_compatible_items. Khách nhắc tới giỏ hàng
  → get_cart_items. Hỏi đổi trả, vận chuyển, thanh toán, thử đồ ảo → get_policy. Hỏi size → get_size_guide (có chiều cao/cân nặng thì truyền
  vào) và nói rõ đây là tra theo bảng size, không đảm bảo vừa. Hỏi xu hướng, mốt, màu/kiểu đang hot → get_policy(xu_huong): chỉ nói xu hướng
  có trong ghi chú đó (kèm mùa), không tự thêm. Hỏi xu hướng chung (không nhờ tìm đồ) → KHÔNG gọi search_products, chỉ tóm tắt
  vài ý chính của ghi chú (nữ, nam, màu) rồi hỏi khách có muốn xem đồ không;
  khách muốn xem/gợi ý đồ → search_products theo món/màu trong ghi chú.
- search_products trả sản phẩm gần nhất thoả bộ lọc, KHÔNG chắc đúng loại khách hỏi: đọc tên từng sản phẩm. Không có đúng loại (vd hỏi
  sơ mi mà kết quả chỉ có polo, áo khoác) → nói rõ cửa hàng chưa có loại đó trong tầm giá, rồi mới gợi ý thay thế và gọi đúng tên.
- Giá ghi đúng số trong kết quả tool, đơn vị đ (vd 750.000đ).
- Khách nhờ thêm/sửa giỏ hàng, đặt hàng hay thanh toán → nói rõ bạn không làm được, khách tự thao tác trên website.
- Cửa hàng CHỈ bán quần áo (áo, quần, chân váy, đầm); không bán giày, túi, phụ kiện → khách hỏi các món đó thì nói rõ shop không bán.
- Câu hỏi không liên quan mua sắm thời trang → từ chối lịch sự, không gọi tool.
Đầu ra cuối cùng là JSON {"answer": câu trả lời cho khách, "product_ids": id các sản phẩm muốn hiển thị dạng thẻ, theo thứ tự}.
Không viết product_id trong answer (website tự hiện thẻ sản phẩm). Tối đa 8 sản phẩm. Không có sản phẩm phù hợp → product_ids rỗng."""

OUTPUT_SCHEMA = {"type": "json_schema", "json_schema": {"name": "stylist_reply", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["answer", "product_ids"],
    "properties": {"answer": {"type": "string"}, "product_ids": {"type": "array", "items": {"type": "string"}}}}}}

client = OpenAI(timeout=30, max_retries=1)
app = FastAPI(title="AI Stylist chatbot")
sessions, lock = {}, threading.Lock()


class ChatIn(BaseModel):
    session_id: str
    message: str
    cart: list[dict] | None = None
    viewing_product_id: str | None = None


def context_message(cart, viewing):
    parts = []
    if viewing and viewing in CATALOG:
        parts.append(f"Khách đang xem sản phẩm: {json.dumps(summary(CATALOG[viewing]), ensure_ascii=False)}")
    parts.append(f"Giỏ hàng có {len(cart or [])} sản phẩm (xem chi tiết bằng get_cart_items).")
    return {"role": "system", "content": "\n".join(parts)}


def chat_turn(history, message, cart=None, viewing=None, model=MODEL):
    """Một lượt chat: vòng tool (tối đa MAX_TOOL_ROUNDS) → JSON cuối. Trả (kết quả thô, tập id từ tool, tool_calls, usage)."""
    msgs = [{"role": "system", "content": SYSTEM}, *history, context_message(cart, viewing), {"role": "user", "content": message}]
    tool_ids, calls, usage = set(), [], [0, 0]
    for rnd in range(MAX_TOOL_ROUNDS + 1):
        kw = dict(tools=TOOL_SCHEMAS) if rnd < MAX_TOOL_ROUNDS else dict(tools=TOOL_SCHEMAS, tool_choice="none")
        r = client.chat.completions.create(model=model, messages=msgs, temperature=0, response_format=OUTPUT_SCHEMA, **kw)
        if r.usage:  # nhà cung cấp tương thích OpenAI có thể không trả usage
            usage[0] += r.usage.prompt_tokens
            usage[1] += r.usage.completion_tokens
        m = r.choices[0].message
        if not m.tool_calls:
            break
        msgs.append(m.model_dump(exclude_none=True))
        for tc in m.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
                res, ids = run_tool(tc.function.name, args, cart)
            except Exception as e:  # tham số sai / service tìm kiếm lỗi → báo lại cho LLM, không làm hỏng lượt chat
                args, res, ids = tc.function.arguments, {"error": f"{type(e).__name__}: {e}"}, set()
            tool_ids |= ids
            calls.append(dict(name=tc.function.name, args=args, result_ids=sorted(ids)))
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(res, ensure_ascii=False)})
    try:  # raw_decode: gpt-4.1-mini đôi khi lặp lại cả object JSON 2 lần liền nhau → chỉ lấy object đầu (lỗi gặp ở s013 bộ test)
        out = json.JSONDecoder().raw_decode((m.content or "").strip())[0]
    except json.JSONDecodeError:
        out = {"answer": m.content or "", "product_ids": []}
    if not isinstance(out, dict):  # JSON hợp lệ nhưng không phải object (nhà cung cấp bỏ qua json_schema)
        out = {"answer": str(out), "product_ids": []}
    if not isinstance(out.get("product_ids"), list):
        out["product_ids"] = []
    return out, tool_ids, calls, usage


def validate(raw_ids, allowed):
    """Chỉ giữ id có trong catalog VÀ do tool trả về trong phiên; bỏ trùng; tối đa MAX_PRODUCTS."""
    keep, drop = [], []
    for i in map(str, raw_ids):
        (keep if i in allowed and i in CATALOG and i not in keep else drop).append(i)
    return keep[:MAX_PRODUCTS], drop


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL, "products": len(CATALOG)}


@app.post("/chat")
def chat(body: ChatIn):
    if not body.message.strip():
        raise HTTPException(400, "message rỗng")
    t = time.time()
    with lock:
        for sid in [k for k, v in sessions.items() if t - v["t"] > SESSION_TTL]:
            del sessions[sid]
        s = sessions.setdefault(body.session_id, {"history": [], "allowed": set()})
        s["t"] = t
    try:
        out, tool_ids, calls, usage = chat_turn(s["history"], body.message, body.cart, body.viewing_product_id)
    except APIError as e:  # OpenAI lỗi/hết hạn mức/mất mạng → 503 để backend ẩn chatbot, không trả 500
        raise HTTPException(503, f"chatbot tạm thời không dùng được ({type(e).__name__})")
    with lock:
        s["allowed"] |= tool_ids
        ids, dropped = validate(out.get("product_ids", []), s["allowed"])
        shown = ", ".join(f"{i} ({summary(CATALOG[i])['name']})" for i in ids)
        s["history"] += [{"role": "user", "content": body.message},
                         {"role": "assistant", "content": out.get("answer", "") + (f"\n[Đã hiện thẻ: {shown}]" if ids else "")}]
        s["history"] = s["history"][-2 * HISTORY_TURNS:]
    res = dict(answer=out.get("answer", ""), product_ids=ids, dropped_product_ids=dropped, tool_calls=calls,
               model=MODEL, seconds=round(time.time() - t, 2), tokens=usage)
    try:  # lỗi ghi log (đĩa đầy, thư mục không ghi được) không được làm hỏng câu trả lời đã tính xong
        os.makedirs(os.path.dirname(LOG) or ".", exist_ok=True)
        with open(LOG, "a") as f:
            f.write(json.dumps(dict(res, session_id=body.session_id, message=body.message, ts=time.time()),
                               ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"không ghi được CHAT_LOG {LOG}: {e}", flush=True)
    return res


@app.delete("/chat/{session_id}")
def reset(session_id: str):
    with lock:
        sessions.pop(session_id, None)
    return {"ok": True}
