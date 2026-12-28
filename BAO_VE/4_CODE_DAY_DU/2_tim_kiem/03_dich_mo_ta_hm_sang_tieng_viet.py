"""Dịch máy chạy LOCAL bằng VinAI Translate v2 (mBART, Anh ↔ Việt). Dùng cho SigLIP2 song ngữ:
  vi2en: dịch truy vấn tiếng Việt của bộ đánh giá sang tiếng Anh (mốc "dịch truy vấn rồi tìm")
  en2vi: dịch mô tả H&M sang tiếng Việt (dữ liệu train song ngữ)

Đọc jsonl, dịch các trường --fields, ghi jsonl mới (các trường được thay bằng bản dịch, giữ bản gốc ở <field>_src).
Câu trùng chỉ dịch một lần. Câu dài bị cắt ở 256 token.
"""
import argparse
import json

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

LANG = {"vi2en": ("vi_VN", "en_XX"), "en2vi": ("en_XX", "vi_VN")}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction", choices=LANG, required=True)
    p.add_argument("--inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fields", default="q_short,q_long")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--beams", type=int, default=4, help="1 = greedy, nhanh hơn nhiều (dùng cho dữ liệu train lớn)")
    a = p.parse_args()

    src, tgt = LANG[a.direction]
    name = f"vinai/vinai-translate-{a.direction}-v2"
    tok = AutoTokenizer.from_pretrained(name, src_lang=src)
    model = AutoModelForSeq2SeqLM.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
    bos = tok.convert_tokens_to_ids(tgt)

    rows = [json.loads(l) for l in open(a.inp)]
    fields = a.fields.split(",")
    texts = sorted({r[f] for r in rows for f in fields if r.get(f)}, key=len)  # gom câu cùng độ dài → batch nhanh
    done = {}
    for i in range(0, len(texts), a.batch):
        b = texts[i:i + a.batch]
        x = tok(b, padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        y = model.generate(**x, decoder_start_token_id=bos, num_beams=a.beams, max_new_tokens=256, early_stopping=True)
        done.update(zip(b, tok.batch_decode(y, skip_special_tokens=True)))
        print(f"{min(i + a.batch, len(texts))}/{len(texts)}", flush=True)

    with open(a.out, "w") as f:
        for r in rows:
            for fl in fields:
                if r.get(fl):
                    r[f"{fl}_src"], r[fl] = r[fl], done[r[fl]]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
