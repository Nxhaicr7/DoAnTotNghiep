"""Kiểm tra dữ liệu VITON-HD trước khi train/đánh giá IDM-VTON (chạy được trên máy local và máy Vast).

Với mỗi dòng "<người> <áo>" trong {phase}_pairs.txt, kiểm tra các file mà VitonHDDataset của IDM-VTON đọc:
  image/<người>.jpg, image-densepose/<người>.jpg, agnostic-mask/<người>_mask.png,
  cloth/<người>.jpg (chế độ paired — dùng khi train và khi chấm SSIM/LPIPS: áo trùng tên người),
  cloth/<áo>.jpg (chế độ unpaired — mặc áo khác);
- đúng kích thước 768x1024 (chỉ đọc header ảnh, nhanh);
- tỉ lệ có caption trong vitonhd_<phase>_tagged.json, tra theo tên áo chế độ paired như dataset gốc
  (thiếu -> dataset gốc dùng chữ "shirts").
Thoát với mã 1 nếu có file thiếu hoặc sai kích thước.
"""
import argparse
import json
import os
import sys

from PIL import Image

FILES = [("image", "{im}"), ("image-densepose", "{im}"), ("agnostic-mask", "{stem}_mask.png"),
         ("cloth", "{im}"), ("cloth", "{c}")]


def check_phase(root, phase, captions_dir):
    with open(os.path.join(root, f"{phase}_pairs.txt")) as f:
        pairs = [line.split() for line in f if line.strip()]
    missing, bad_size, n_files = [], [], 0
    for im, c in pairs:
        for folder, pattern in FILES:
            name = pattern.format(im=im, c=c, stem=os.path.splitext(im)[0])
            path = os.path.join(root, phase, folder, name)
            n_files += 1
            if not os.path.exists(path):
                missing.append(path)
                continue
            with Image.open(path) as img:
                if img.size != (768, 1024):
                    bad_size.append((path, img.size))

    captions_path = os.path.join(captions_dir, f"vitonhd_{phase}_tagged.json")
    with open(captions_path) as f:
        tagged = {e["file_name"] for e in json.load(f)["data"]}
    clothes = {im for im, _ in pairs}  # paired: c_name = im_name
    result = {
        "pairs": len(pairs),
        "files_checked": n_files,
        "missing": len(missing),
        "wrong_size": len(bad_size),
        "cloth_with_caption": f"{len(clothes & tagged)}/{len(clothes)}",
    }
    for path in missing[:5]:
        print("  thiếu:", path)
    for path, size in bad_size[:5]:
        print("  sai kích thước:", path, size)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="thư mục chứa train_pairs.txt, test_pairs.txt, train/, test/")
    p.add_argument("--captions_dir", required=True, help="thư mục repo IDM-VTON (có vitonhd_*_tagged.json)")
    p.add_argument("--phases", nargs="+", default=["train", "test"])
    args = p.parse_args()

    ok = True
    for phase in args.phases:
        result = check_phase(args.root, phase, args.captions_dir)
        print(phase, json.dumps(result, ensure_ascii=False))
        ok &= result["missing"] == 0 and result["wrong_size"] == 0
    print("DATASET_OK" if ok else "DATASET_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
