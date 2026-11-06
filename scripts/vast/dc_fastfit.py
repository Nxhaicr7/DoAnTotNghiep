"""FastFit-SR-1024 trên DressCode test PAIRED, dùng đúng dữ liệu của infer_datasets.py gốc (person, cloth, mask,
dwpose của DressCode-Test; ảnh 768×1024; nhãn upper/lower/overall) nhưng đưa ảnh PIL vào pipeline.

Lý do không gọi thẳng infer_datasets.py: bản code hiện tại của tác giả lỗi khi nhận tensor từ DataLoader
(pipeline_fastfit.py dòng 150 gọi person_img.size[1] — với tensor .size là hàm → TypeError), nên lượt chạy thử
không sinh được ảnh nào. Đường PIL là đường demo của tác giả dùng, chạy được.

    python dc_fastfit.py --data /workspace/compare_data/dc/fastfit --out .../dc/fastfit_raw
"""
import argparse
import os
import sys

FF = os.environ.get("FASTFIT_DIR", "/workspace/FastFit")
sys.path.insert(0, FF)

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from module.pipeline_fastfit import FastFitPipeline  # noqa: E402

LABEL = {"upper": "upper", "lower": "lower", "dresses": "overall"}
SIZE = (768, 1024)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default=os.path.join(FF, "Models/FastFit-SR-1024"))
    args = ap.parse_args()

    pipeline = FastFitPipeline(base_model_path=args.model, device="cuda", mixed_precision="bf16", allow_tf32=True)
    os.makedirs(args.out, exist_ok=True)
    rows = [l.split() for l in open(os.path.join(args.data, "test_pairs_unpaired.txt")) if l.strip()]
    for person, _, cat in rows:
        dst = os.path.join(args.out, person)
        if os.path.exists(dst):
            continue
        stem = os.path.splitext(person)[0]
        load = lambda sub, name, mode="RGB": Image.open(os.path.join(args.data, sub, name)).convert(mode).resize(SIZE)
        with torch.no_grad():
            result = pipeline(person=load("person", person), mask=load("mask", f"{stem}.png", "L"),
                              ref_images=[load("cloth", person.replace("_0.jpg", "_1.jpg"))],
                              ref_labels=[LABEL[cat]], ref_attention_masks=[1], pose=load("dwpose", f"{stem}.png"),
                              num_inference_steps=args.steps, guidance_scale=args.guidance,
                              generator=torch.Generator(device="cuda").manual_seed(args.seed), return_pil=True)[0]
        result.save(dst, quality=95)
    print("Xong", args.out)


if __name__ == "__main__":
    main()
