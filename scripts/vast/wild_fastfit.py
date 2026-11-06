"""FastFit-SR-1024 (một món đồ) trên ảnh ĐỜI THƯỜNG, theo tiền xử lý demo của tác giả (app.py):
cắt giữa 3:4 → 768×1024 → DWPose + DensePose + SCHP (lip, atr) → mask theo loại đồ (cloth_agnostic_mask, đúng một
món — demo dùng mask nhiều món cho bản MR) → ảnh đồ 768×1024 → sinh ảnh. Thông số như lệnh đánh giá trong README:
50 bước, guidance 2.5, bf16; seed 42.

Đọc <data>/wild.jsonl, lưu <out>/<id>.jpg, <out>/masks/<id>.jpg và <out>/log.jsonl.
Chạy bằng venv FastFit:  python wild_fastfit.py --data /workspace/compare_data/wild --out .../wild/fastfit
"""
import argparse
import json
import os
import sys
import time
import traceback

FF = os.environ.get("FASTFIT_DIR", "/workspace/FastFit")
sys.path.insert(0, FF)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from module.pipeline_fastfit import FastFitPipeline  # noqa: E402
from parse_utils import DWposeDetector, DensePose, SCHP, cloth_agnostic_mask  # noqa: E402

PART = {"upper": "upper", "lower": "lower", "dress": "overall"}
SIZE = (768, 1024)


def center_crop_34(img):  # giống center_crop_to_aspect_ratio(img, 3/4) của demo
    w, h = img.size
    if w / h > 3 / 4:
        nw = int(h * 3 / 4)
        return img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    nh = int(w * 4 / 3)
    return img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--util", default=os.path.join(FF, "Models/Human-Toolkit"))
    ap.add_argument("--model", default=os.path.join(FF, "Models/FastFit-SR-1024"))
    args = ap.parse_args()

    dwpose = DWposeDetector(pretrained_model_name_or_path=os.path.join(args.util, "DWPose"), device="cpu")
    densepose = DensePose(model_path=os.path.join(args.util, "DensePose"), device="cuda")
    schp_lip = SCHP(ckpt_path=os.path.join(args.util, "SCHP", "schp-lip.pth"), device="cuda")
    schp_atr = SCHP(ckpt_path=os.path.join(args.util, "SCHP", "schp-atr.pth"), device="cuda")
    pipeline = FastFitPipeline(base_model_path=args.model, device="cuda", mixed_precision="bf16", allow_tf32=True)

    samples = [json.loads(l) for l in open(os.path.join(args.data, "wild.jsonl"))][:args.limit]
    os.makedirs(os.path.join(args.out, "masks"), exist_ok=True)
    with open(os.path.join(args.out, "log.jsonl"), "a") as log:
        for s in samples:
            dst = os.path.join(args.out, f"{s['id']}.jpg")
            if os.path.exists(dst):
                continue
            t, rec = time.time(), {"id": s["id"], "category": s["category"]}
            try:
                person = center_crop_34(Image.open(os.path.join(args.data, s["person"])).convert("RGB"))
                person = person.resize(SIZE, Image.LANCZOS)
                cloth = Image.open(os.path.join(args.data, s["cloth"])).convert("RGB").resize(SIZE, Image.LANCZOS)
                pose = dwpose(person)
                if not isinstance(pose, Image.Image):
                    raise RuntimeError("DWPose không tìm thấy người")
                mask = cloth_agnostic_mask(np.array(densepose(person)), np.array(schp_lip(person)),
                                           np.array(schp_atr(person)), part=PART[s["category"]])
                with torch.no_grad():
                    result = pipeline(person=person, mask=mask, ref_images=[cloth], ref_labels=[PART[s["category"]]],
                                      ref_attention_masks=[1], pose=pose, num_inference_steps=args.steps,
                                      guidance_scale=args.guidance,
                                      generator=torch.Generator(device="cuda").manual_seed(args.seed),
                                      return_pil=True)[0]
                result.save(dst, quality=95)
                m = np.array(mask.convert("L").resize(SIZE)) > 127
                vis = np.array(person).copy()
                vis[m] = (vis[m] * 0.3 + np.array([255, 0, 0]) * 0.7).astype(np.uint8)
                Image.fromarray(vis).save(os.path.join(args.out, "masks", f"{s['id']}.jpg"), quality=90)
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            rec["sec"] = round(time.time() - t, 2)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    print("Xong", args.out)


if __name__ == "__main__":
    main()
