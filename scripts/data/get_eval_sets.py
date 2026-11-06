"""Tải 2 bộ CHỈ ĐỂ ĐÁNH GIÁ (không có ảnh đáp án, không dùng để train), đều mở, không cần duyệt:

- Tstars-VTON (Taobao, CC BY-NC-ND): ảnh người đời thường (nhãn ánh sáng/nền/độ nét). Tải 5 shard (5×1,46 GB), chỉ giữ
  mẫu thử ĐÚNG MỘT món thuộc up / pant / skirt / dress → <out>/Tstars/<loại>/<idx>_model.jpg, <idx>_cloth.jpg + meta_s<shard>.jsonl
- VTONQA (CC BY 4.0): 279 ảnh người toàn thân (nhiều người Đông Á), 80 ảnh đồ, 750 cặp upper/lower/whole
  → <out>/VTONQA/dataset/...

    ../../.venv/bin/python get_eval_sets.py
"""
import argparse
import json
import os
import urllib.parse
import urllib.request

import pyarrow.parquet as pq

HF = "https://huggingface.co/datasets/"
GARMENTS = ["up", "coat", "pant", "skirt", "dress", "shoes", "bag", "hat"]
KEEP = {"up", "pant", "skirt", "dress"}


def download(url, dst):
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    urllib.request.urlretrieve(url, dst + ".part")
    os.replace(dst + ".part", dst)


def get_tstars(out, shard):
    root = os.path.join(out, "Tstars")
    local = os.path.join(root, "_parquet", f"Tstars-VTON-{shard:05d}.parquet")
    print("Tstars: tải", local, flush=True)
    download(f"{HF}TaobaoTmall-AlgorithmProducts/Tstars-VTON/resolve/main/Tstars-VTON-{shard:05d}.parquet", local)
    pf, n = pq.ParquetFile(local), 0
    with open(os.path.join(root, f"meta_s{shard}.jsonl"), "w") as meta:
        for g in range(pf.num_row_groups):
            for i, row in enumerate(pf.read_row_group(g).to_pylist()):
                items = [k for k in GARMENTS if row.get(k)]
                if len(items) != 1 or items[0] not in KEEP:
                    continue
                cat, idx = items[0], f"s{shard}_g{g}_{i}"
                os.makedirs(os.path.join(root, cat), exist_ok=True)
                for key, suffix in [("model", "model"), (cat, "cloth")]:
                    with open(os.path.join(root, cat, f"{idx}_{suffix}.jpg"), "wb") as f:
                        f.write(row[key]["bytes"])
                meta.write(json.dumps({"id": idx, "category": cat, "caption": row.get("short_caption"),
                                       "model_info": row.get("model_info"), "cloth_info": row.get(f"{cat}_info")},
                                      ensure_ascii=False) + "\n")
                n += 1
    print(f"Tstars: {n} mẫu một món -> {root}", flush=True)


def get_vtonqa(out):
    # API "tree" chỉ trả trang đầu (~1.000 file) → dùng danh sách siblings đầy đủ
    with urllib.request.urlopen("https://huggingface.co/api/datasets/weixiny0408/vtonqa", timeout=60) as r:
        files = [x["rfilename"] for x in json.load(r)["siblings"] if x["rfilename"].startswith("dataset/")]
    print(f"VTONQA: {len(files)} file", flush=True)
    for p in files:
        download(f"{HF}weixiny0408/vtonqa/resolve/main/{urllib.parse.quote(p)}", os.path.join(out, "VTONQA", p))
    print("VTONQA: xong", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../../eval_sets")
    ap.add_argument("--tstars-shards", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    get_vtonqa(args.out)
    for shard in args.tstars_shards:
        get_tstars(args.out, shard)


if __name__ == "__main__":
    main()
