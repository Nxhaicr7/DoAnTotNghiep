"""IDM-VTON trên ảnh ĐỜI THƯỜNG, đúng pipeline demo gradio của tác giả (gradio_demo/app.py, start_tryon):
cắt giữa 3:4 → 768×1024 → OpenPose + human parsing → get_mask_location('hd', loại đồ) → DensePose → sinh ảnh.
Thông số mặc định của demo: 30 bước, guidance 2.0, seed 42, fp16. Chỉ khác demo: chọn loại đồ (demo cố định áo).

Đọc <data>/wild.jsonl, lưu <out>/<id>.jpg, <out>/masks/<id>.jpg (vùng bị che) và <out>/log.jsonl (giây/ảnh, lỗi).
Chạy bằng venv IDM-VTON:  python wild_idm.py --data /workspace/compare_data/wild --out /workspace/results/compare/wild/idm
"""
import argparse
import json
import os
import sys
import time
import traceback

IDM = os.environ.get("IDM_DIR", "/workspace/IDM-VTON")
os.chdir(IDM)  # demo dùng đường dẫn tương đối ./configs, ./ckpt
sys.path[:0] = [IDM, os.path.join(IDM, "gradio_demo")]

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402
from torchvision.transforms.functional import to_pil_image  # noqa: E402

import apply_net  # noqa: E402
from detectron2.data.detection_utils import convert_PIL_to_numpy, _apply_exif_orientation  # noqa: E402
from preprocess.humanparsing.run_parsing import Parsing  # noqa: E402
from preprocess.openpose.run_openpose import OpenPose  # noqa: E402
from src.tryon_pipeline import StableDiffusionXLInpaintPipeline as TryonPipeline  # noqa: E402
from src.unet_hacked_garmnet import UNet2DConditionModel as UNet2DConditionModel_ref  # noqa: E402
from src.unet_hacked_tryon import UNet2DConditionModel  # noqa: E402
from transformers import (AutoTokenizer, CLIPImageProcessor, CLIPTextModel,  # noqa: E402
                          CLIPTextModelWithProjection, CLIPVisionModelWithProjection)
from diffusers import AutoencoderKL, DDPMScheduler  # noqa: E402
from utils_mask import get_mask_location  # noqa: E402

CATEGORY = {"upper": "upper_body", "lower": "lower_body", "dress": "dresses"}
BASE, DEVICE, DT = "yisol/IDM-VTON", "cuda", torch.float16
tensor_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])


def load_pipe():
    kw = dict(torch_dtype=DT)
    pipe = TryonPipeline.from_pretrained(
        BASE,
        unet=UNet2DConditionModel.from_pretrained(BASE, subfolder="unet", **kw),
        vae=AutoencoderKL.from_pretrained(BASE, subfolder="vae", **kw),
        feature_extractor=CLIPImageProcessor(),
        text_encoder=CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder", **kw),
        text_encoder_2=CLIPTextModelWithProjection.from_pretrained(BASE, subfolder="text_encoder_2", **kw),
        tokenizer=AutoTokenizer.from_pretrained(BASE, subfolder="tokenizer", use_fast=False),
        tokenizer_2=AutoTokenizer.from_pretrained(BASE, subfolder="tokenizer_2", use_fast=False),
        scheduler=DDPMScheduler.from_pretrained(BASE, subfolder="scheduler"),
        image_encoder=CLIPVisionModelWithProjection.from_pretrained(BASE, subfolder="image_encoder", **kw),
        **kw,
    )
    pipe.unet_encoder = UNet2DConditionModel_ref.from_pretrained(BASE, subfolder="unet_encoder", **kw)
    pipe.to(DEVICE)
    pipe.unet_encoder.to(DEVICE)
    return pipe


def center_crop_34(img):  # giống is_checked_crop=True của demo
    w, h = img.size
    tw, th = int(min(w, h * 3 / 4)), int(min(h, w * 4 / 3))
    return img.crop(((w - tw) / 2, (h - th) / 2, (w + tw) / 2, (h + th) / 2))


def tryon(pipe, parsing, openpose, person, cloth, category, caption, steps, guidance, seed):
    garm = cloth.convert("RGB").resize((768, 1024))
    human = center_crop_34(person.convert("RGB")).resize((768, 1024))
    keypoints = openpose(human.resize((384, 512)))
    model_parse, _ = parsing(human.resize((384, 512)))
    mask, _ = get_mask_location("hd", CATEGORY[category], model_parse, keypoints)
    mask = mask.resize((768, 1024))
    mask_gray = to_pil_image(((1 - transforms.ToTensor()(mask)) * tensor_transform(human) + 1.0) / 2.0)

    args = apply_net.create_argument_parser().parse_args(
        ("show", "./configs/densepose_rcnn_R_50_FPN_s1x.yaml", "./ckpt/densepose/model_final_162be9.pkl",
         "dp_segm", "-v", "--opts", "MODEL.DEVICE", "cuda"))
    pose = args.func(args, convert_PIL_to_numpy(_apply_exif_orientation(human.resize((384, 512))), format="BGR"))
    pose = Image.fromarray(pose[:, :, ::-1]).resize((768, 1024))

    neg = "monochrome, lowres, bad anatomy, worst quality, low quality"
    with torch.no_grad(), torch.cuda.amp.autocast(), torch.inference_mode():
        pe, npe, ppe, nppe = pipe.encode_prompt("model is wearing " + caption, num_images_per_prompt=1,
                                                do_classifier_free_guidance=True, negative_prompt=neg)
        pe_c, _, _, _ = pipe.encode_prompt(["a photo of " + caption], num_images_per_prompt=1,
                                           do_classifier_free_guidance=False, negative_prompt=[neg])
        out = pipe(
            prompt_embeds=pe.to(DEVICE, DT), negative_prompt_embeds=npe.to(DEVICE, DT),
            pooled_prompt_embeds=ppe.to(DEVICE, DT), negative_pooled_prompt_embeds=nppe.to(DEVICE, DT),
            num_inference_steps=steps, generator=torch.Generator(DEVICE).manual_seed(seed), strength=1.0,
            pose_img=tensor_transform(pose).unsqueeze(0).to(DEVICE, DT), text_embeds_cloth=pe_c.to(DEVICE, DT),
            cloth=tensor_transform(garm).unsqueeze(0).to(DEVICE, DT), mask_image=mask, image=human,
            height=1024, width=768, ip_adapter_image=garm, guidance_scale=guidance,
        )[0]
    return out[0], mask_gray


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="chạy thử N mẫu đầu")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    samples = [json.loads(l) for l in open(os.path.join(args.data, "wild.jsonl"))][:args.limit]
    os.makedirs(os.path.join(args.out, "masks"), exist_ok=True)
    pipe, parsing, openpose = load_pipe(), Parsing(0), OpenPose(0)
    openpose.preprocessor.body_estimation.model.to(DEVICE)
    with open(os.path.join(args.out, "log.jsonl"), "a") as log:
        for s in samples:
            dst = os.path.join(args.out, f"{s['id']}.jpg")
            if os.path.exists(dst):
                continue
            t, rec = time.time(), {"id": s["id"], "category": s["category"]}
            try:
                img, mask_gray = tryon(pipe, parsing, openpose, Image.open(os.path.join(args.data, s["person"])),
                                       Image.open(os.path.join(args.data, s["cloth"])), s["category"],
                                       s["caption"], args.steps, args.guidance, args.seed)
                img.save(dst, quality=95)
                mask_gray.save(os.path.join(args.out, "masks", f"{s['id']}.jpg"), quality=90)
            except Exception as e:  # ghi lại lỗi tiền xử lý (VD không thấy người) thay vì dừng cả lượt chạy
                rec["error"] = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            rec["sec"] = round(time.time() - t, 2)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    print("Xong", args.out)


if __name__ == "__main__":
    main()
