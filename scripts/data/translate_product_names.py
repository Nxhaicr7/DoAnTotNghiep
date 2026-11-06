"""Dịch tên sản phẩm shop Hàn (musinsa, 29cm — tiếng Hàn/Anh) sang tên tiếng Việt cho web + chatbot.

Kết quả: train_data/product_names_vi.json {"<source>:<id>": "tên tiếng Việt"} (có cache: chạy lại chỉ dịch phần còn thiếu).
Tên gốc vẫn giữ ở trường name của products.jsonl. Chạy xong → chạy lại scripts/data/build_products.py.
  ~/miniconda3/envs/idvision/bin/python scripts/data/translate_product_names.py
"""
import json
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)  # OPENAI_API_KEY, CHAT_MODEL từ .env ở thư mục gốc repo
OUT = "train_data/product_names_vi.json"
MODEL = os.environ.get("CHAT_MODEL", "gpt-4.1-mini")
BATCH = 40
PROMPT = """Dịch tên sản phẩm thời trang (tiếng Hàn hoặc tiếng Anh) sang tên sản phẩm tiếng Việt tự nhiên như shop Việt Nam đặt:
loại đồ + kiểu dáng/chất liệu + màu. Quy tắc:
- Chỉ trả tên tiếng Việt: KHÔNG chứa chữ Hàn, KHÔNG lặp lại tên gốc phía sau.
- Màu: chỉ ghi khi tên gốc có màu cụ thể (dịch sang tiếng Việt). "[2color]", "3 COLOR"... nghĩa là nhiều màu → không ghi màu nào.
- Không thêm thông tin không có trong tên gốc. Bỏ chữ quảng cáo trong ngoặc (vd [서강준 PICK], [ONLY OUTLET], [11th]).
- Giữ mã sản phẩm dạng chữ Latin + số (vd MDPT021, MOD7s). Tên dòng sản phẩm tiếng Anh không dịch được thì giữ nguyên.
- Trường "loai" chỉ để biết đúng loại đồ; tên phải bắt đầu bằng loại đồ cụ thể (áo sơ mi, quần ống rộng, chân váy, đầm...).
Trả JSON {"names": {"<key>": "<tên tiếng Việt>"}} cho đúng mọi key được gửi."""
SCHEMA = {"type": "json_schema", "json_schema": {"name": "names", "strict": False, "schema": {
    "type": "object", "properties": {"names": {"type": "object", "additionalProperties": {"type": "string"}}}, "required": ["names"]}}}
CAT_VI = {"upper": "áo", "lower": "quần/chân váy", "dress": "đầm", "other": "khác"}


def main():
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    todo = {}
    for p in map(json.loads, open("train_data/products.jsonl")):
        k = f"{p['source']}:{p['id']}"
        if p["source"] in ("musinsa", "29cm") and k not in done:
            todo[k] = dict(name=p["name"], loai=CAT_VI[p["category"]] + (f" ({p['sub']})" if p["sub"] else ""))
    client, keys, tokens = OpenAI(), list(todo), [0, 0]
    print(f"cần dịch {len(keys)} tên, model {MODEL}")
    for b in range(0, len(keys), BATCH):
        part = {k: todo[k] for k in keys[b:b + BATCH]}
        r = client.chat.completions.create(model=MODEL, temperature=0, response_format=SCHEMA, messages=[
            {"role": "system", "content": PROMPT}, {"role": "user", "content": json.dumps(part, ensure_ascii=False)}])
        tokens[0] += r.usage.prompt_tokens
        tokens[1] += r.usage.completion_tokens
        names = json.loads(r.choices[0].message.content)["names"]
        done.update({k: v.strip() for k, v in names.items() if k in part and v.strip()})
        json.dump(done, open(OUT + ".tmp", "w"), ensure_ascii=False, indent=0)
        os.replace(OUT + ".tmp", OUT)
        print(f"{min(b + BATCH, len(keys))}/{len(keys)} tokens vào/ra {tokens}", flush=True)
    print(f"còn thiếu {sum(k not in done for k in keys)} tên (chạy lại để dịch nốt)")


if __name__ == "__main__":
    main()
