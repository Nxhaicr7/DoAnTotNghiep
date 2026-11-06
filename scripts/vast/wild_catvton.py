"""CatVTON (checkpoint mix, 1024×768) trên ảnh ĐỜI THƯỜNG, đúng pipeline demo của tác giả (app.py, submit_function):
resize_and_crop người / resize_and_padding đồ → AutoMasker (DensePose + SCHP, theo loại đồ) → làm mờ mask → sinh ảnh.
Thông số mặc định của demo: 50 bước, guidance 2.5, seed 42, bf16.

Đọc <data>/wild.jsonl, lưu <out>/<id>.jpg, <out>/masks/<id>.jpg và <out>/log.jsonl.
Chạy bằng venv CatVTON:  python wild_catvton.py --data /workspace/compare_data/wild --out .../wild/catvton
"""
import argparse
import json
import os
import sys
import time
import traceback

CAT = os.environ.get("CATVTON_DIR", "/workspace/CatVTON")
sys.path.insert(0, CAT)

import torch  # noqa: E402
from diffusers.image_processor import VaeImageProcessor  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from PIL import Image  # noqa: E402

from model.cloth_masker import AutoMasker, vis_mask  # noqa: E402
from model.pipeline import CatVTONPipeline  # noqa: E402
from utils import init_weight_dtype, resize_and_crop, resize_and_padding  # noqa: E402

MASK_TYPE = {"upper": "upper", "lower": "lower", "dress": "overall"}
W, H = 768, 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    repo = snapshot_download("zhengchong/CatVTON")
    pipeline = CatVTONPipeline(base_ckpt="booksforcharlie/stable-diffusion-inpainting", attn_ckpt=repo,
                               attn_ckpt_version="mix", weight_dtype=init_weight_dtype("bf16"), use_tf32=True,
                               device="cuda", skip_safety_check=True)  # như inference.py; base chỉ tải unet+scheduler
    mask_processor = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True,
                                       do_convert_grayscale=True)
    automasker = AutoMasker(densepose_ckpt=os.path.join(repo, "DensePose"), schp_ckpt=os.path.join(repo, "SCHP"),
                            device="cuda")

    samples = [json.loads(l) for l in open(os.path.join(args.data, "wild.jsonl"))][:args.limit]
    os.makedirs(os.path.join(args.out, "masks"), exist_ok=True)
    with open(os.path.join(args.out, "log.jsonl"), "a") as log:
        for s in samples:
            dst = os.path.join(args.out, f"{s['id']}.jpg")
            if os.path.exists(dst):
                continue
            t, rec = time.time(), {"id": s["id"], "category": s["category"]}
            try:
                person = resize_and_crop(Image.open(os.path.join(args.data, s["person"])).convert("RGB"), (W, H))
                cloth = resize_and_padding(Image.open(os.path.join(args.data, s["cloth"])).convert("RGB"), (W, H))
                mask = automasker(person, MASK_TYPE[s["category"]])["mask"]
                mask = mask_processor.blur(mask, blur_factor=9)
                result = pipeline(image=person, condition_image=cloth, mask=mask, num_inference_steps=args.steps,
                                  guidance_scale=args.guidance,
                                  generator=torch.Generator(device="cuda").manual_seed(args.seed))[0]
                result.save(dst, quality=95)
                vis_mask(person, mask).save(os.path.join(args.out, "masks", f"{s['id']}.jpg"), quality=90)
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            rec["sec"] = round(time.time() - t, 2)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    print("Xong", args.out)


if __name__ == "__main__":
    main()
