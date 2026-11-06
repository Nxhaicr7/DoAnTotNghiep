"""Tải MỘT PHẦN một bộ dữ liệu đóng gói zip lớn trên HF, không cần tải cả file, không cần form duyệt.

- dresscode: bản sao JianhaoZeng/Dresscode (zip 74 GB chia 2 phần). Mặc định lấy images (ảnh người + ảnh đồ),
  label_maps, keypoints (~12 GB), bỏ dense/skeletons (~61 GB) vì DensePose sẽ tự tạo lại bằng pipeline chung.
  Giấy phép gốc DressCode: chỉ dùng phi thương mại, học thuật — ghi nguồn (Morelli et al., ECCV 2022).
- vivid: alibaba-yuanjing-aigclab/ViViD (zip 32 GB, Apache-2.0). Ảnh đồ ở images/, người mặc ở videos/ (mp4,
  832×624) → phải tự trích khung hình. Bố cục <bộ>/<loại đồ>/<thư mục>/ giống DressCode.

Ảnh trong zip không nén và các file cùng thư mục nằm liền nhau, nên chia thành từng khúc ~64 MB và tải song song
bằng HTTP Range. Chạy lại thì bỏ qua file đã có.

    python3 get_zip_subset.py                                   # DressCode -> DoAnTotNghiep/DressCode/...
    python3 get_zip_subset.py --dataset vivid --cats lower_body dresses --folders images videos
"""
import argparse
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

from remote_zip import open_remote_zip

HF = "https://huggingface.co/datasets/"
PRESETS = {
    "dresscode": [HF + "JianhaoZeng/Dresscode/resolve/main/DressCode_part_aa",
                  HF + "JianhaoZeng/Dresscode/resolve/main/DressCode_part_ab"],
    "vivid": [HF + "alibaba-yuanjing-aigclab/ViViD/resolve/main/ViViD.zip"],
}
CHUNK = 64 << 20


def make_chunks(members):
    """Gom các file liền nhau (theo vị trí trong zip) thành khúc ~CHUNK byte."""
    chunks, cur = [], []
    for m in sorted(members, key=lambda m: m.header_offset):
        if cur and m.header_offset + m.compress_size - cur[0].header_offset > CHUNK:
            chunks.append(cur)
            cur = []
        cur.append(m)
    if cur:
        chunks.append(cur)
    return chunks


def fetch_chunk(remote, chunk, out_root):
    start = chunk[0].header_offset
    last = chunk[-1]
    end = last.header_offset + 30 + len(last.orig_filename.encode()) + 1024 + last.compress_size  # dư cho extra field
    data = remote._fetch(start, min(end, remote.size))
    n = 0
    for m in chunk:
        o = m.header_offset - start
        assert data[o:o + 4] == b"PK\x03\x04", m.filename
        name_len, extra_len = struct.unpack("<HH", data[o + 26:o + 30])
        body = data[o + 30 + name_len + extra_len:][:m.compress_size]
        if m.compress_type == 8:  # một số file json được nén deflate; ảnh thì không nén
            body = zlib.decompress(body, -15)
        path = os.path.join(out_root, m.filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".part", "wb") as f:
            f.write(body)
        os.replace(path + ".part", path)
        n += len(body)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=PRESETS, default="dresscode")
    ap.add_argument("--out", default="../..")
    ap.add_argument("--cats", nargs="+", default=["upper_body", "lower_body", "dresses"])
    ap.add_argument("--folders", nargs="+", default=["images", "label_maps", "keypoints"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    z = open_remote_zip(PRESETS[args.dataset])
    wanted, todo = [], []
    for m in z.infolist():
        p = m.filename.split("/")
        if m.is_dir():
            continue
        if m.filename.endswith(".txt"):  # file cặp train/test + readme: nhỏ, có nén → đọc thẳng bằng zipfile
            path = os.path.join(args.out, m.filename)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(z.read(m))
        elif len(p) == 4 and p[1] in args.cats and p[2] in args.folders:
            wanted.append(m)
    for m in wanted:
        assert m.compress_type in (0, 8), f"{m.filename}: kiểu nén {m.compress_type} chưa hỗ trợ"
        path = os.path.join(args.out, m.filename)
        if not (os.path.exists(path) and os.path.getsize(path) == m.file_size):
            todo.append(m)
    total = sum(m.compress_size for m in todo)
    print(f"Cần {len(wanted)} file, còn thiếu {len(todo)} file ({total / 1e9:.2f} GB)", flush=True)

    chunks = make_chunks(todo)
    remote = z.fp  # _fetch không dùng trạng thái đọc chung nên các luồng dùng chung được
    done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(fetch_chunk, remote, c, args.out) for c in chunks]
        for k, fu in enumerate(as_completed(futs), 1):
            done += fu.result()
            if k % 10 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} khúc, {done / 1e9:.2f}/{total / 1e9:.2f} GB", flush=True)
    print("Xong:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
