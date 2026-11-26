# eval_sets — bộ dữ liệu chỉ dùng để đánh giá

Thư mục này nặng ~10 GB (24.821 file) nên không đưa lên Git. Git chỉ giữ README này và `MANIFEST.sha256`
(sha256 của từng file, đường dẫn tính từ `eval_sets/`), đủ để tải lại và kiểm đúng từng byte bộ đã dùng trong báo cáo.

| Thư mục | Số file | Dung lượng | Nguồn | Giấy phép |
|---|---|---|---|---|
| `Tstars/` | 1.210 | 8,5 GB (gồm 5 shard parquet gốc trong `_parquet/`) | HF dataset `TaobaoTmall-AlgorithmProducts/Tstars-VTON`, shard 0–4 | CC BY-NC-ND |
| `VTONQA/` | 2.010 | 123 MB | HF dataset `weixiny0408/vtonqa` | CC BY 4.0 |
| `DressCode-Test/` | 21.601 | 1,4 GB | HF dataset `zhengchong/DressCode-Test` (chỉ tập test của DressCode) | theo giấy phép DressCode, không phát tán lại |

## Tải lại

```bash
# Tstars + VTONQA (chạy trong scripts/data/, mặc định ghi vào ../../eval_sets)
cd scripts/data && python get_eval_sets.py

# DressCode-Test: tải dataset zhengchong/DressCode-Test trên Hugging Face, giải nén sao cho có
# eval_sets/DressCode-Test/DressCode-Test/{cloth,dwpose,mask,person,test_pairs_unpaired.txt}
```

`get_eval_sets.py` tải bản mới nhất trên Hugging Face (không ghim revision), nên sau khi tải phải kiểm lại:

```bash
cd eval_sets && sha256sum --quiet -c MANIFEST.sha256   # không in gì = khớp bộ đã dùng
```

Dựng lại manifest (khi cố ý đổi bộ đánh giá):

```bash
cd eval_sets && find . -type f ! -name '*.log' ! -name README.md ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256
```
