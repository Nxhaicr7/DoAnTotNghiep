# chatbot-service

Trợ lý phối đồ: khách chat bằng tiếng Việt, chatbot dùng LLM (OpenAI, mặc định `gpt-4.1-mini`) gọi tool để tìm sản phẩm, gợi ý đồ
phối, đọc giỏ hàng, trả lời chính sách, tra bảng size. Cổng mặc định 8003. Không cần GPU.

Sản phẩm chatbot hiển thị luôn được kiểm phía server: chỉ giữ `product_id` do tool trả về trong phiên và có trong dữ liệu sản phẩm,
nên LLM không thể bịa ra sản phẩm.

## Chuẩn bị

- `data/products.jsonl`: dữ liệu 6.020 sản phẩm (cùng bộ đã nạp vào catalog-service, cùng id).
- `.env`: chép từ `.env.example`, điền `OPENAI_API_KEY`. Điền thêm `GEMINI_API_KEY` để khi OpenAI lỗi thì tự chuyển sang Gemini
  (`CHAT_FALLBACK_MODEL`, mặc định `gemini-flash-latest`); trường `model` trong phản hồi cho biết model nào đã trả lời.
- search-service phải đang chạy ở `SEARCH_URL`.

```bash
pip install -r requirements.txt
cp .env.example .env
uvicorn app:app --host 0.0.0.0 --port 8003
```

Mỗi lượt chat khoảng 2,5–3 s.

## API

**`POST /chat`**

```json
{"session_id": "abc", "message": "tìm áo sơ mi trắng nam dưới 800k",
 "cart": [{"product_id": "1056317851", "quantity": 1, "size": "M"}],
 "viewing_product_id": "1033853"}
```

`cart` và `viewing_product_id` không bắt buộc. `cart` phải do backend lấy từ phiên đăng nhập, không lấy từ trình duyệt.

Trả về `{answer, product_ids, dropped_product_ids, tool_calls, model, seconds, tokens}`:
- `product_ids`: sản phẩm cần hiện dạng thẻ (tối đa 8). Backend kiểm lại giá, tồn kho, trạng thái trước khi hiển thị.
- `dropped_product_ids`: id LLM đưa ra nhưng bị server loại (để theo dõi).

Lỗi: 400 khi `message` rỗng; 503 khi OpenAI lỗi hoặc mất mạng (và Gemini dự phòng, nếu có, cũng lỗi) (backend nên ẩn khung chat và báo thử lại sau).

**`DELETE /chat/{session_id}`** xoá lịch sử phiên. Phiên không hoạt động 2 giờ tự xoá. **`GET /health`**.

## Ghi chú

- Chatbot không thêm/sửa giỏ hàng, không đặt hàng hay thanh toán.
- Nội dung chính sách, ghi chú xu hướng, bảng size nằm trong `data/policy.json` và `data/size_guide.json` (cập nhật xu hướng mỗi mùa).
  Bảng size này cũng là bảng size chung đã nạp vào catalog-service.
- Mỗi lượt chat được ghi vào `logs/chat_log.jsonl` (có câu khách gõ); lịch sử phiên chỉ giữ trong RAM.
