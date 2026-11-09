"""Service thử đồ ảo: DeCo-VTON 512×384, 10 bước, ckpt fine-tune của đồ án (runs/wise_ft3/a07, PROJECT_STATUS mục 38).

Luồng: ảnh người + ảnh sản phẩm + loại (upper | lower; dress chỉ còn cho script train/đánh giá — API web không nhận đầm)
  1. cắt giữa ảnh người về tỉ lệ 3:4, thu về 384×512; ảnh đồ thu + đệm trắng (giống lúc chấm mù);
  2. AutoMasker (DensePose + SCHP) → mask đồ đang mặc. (shape_mask=True: cộng vùng theo dáng đồ MỚI — đã thử 18/10, model gốc
     KHÔNG tốt hơn, có mẫu tệ hơn → mặc định TẮT; shape_mask.py chỉ dùng làm tăng cường mask khi fine-tune);
  3. DeCo-VTON sinh ảnh 384×512;
  4. dán lại (repaint): chỉ lấy vùng mask (nới + làm mềm) từ ảnh sinh, phóng về độ phân giải GỐC của vùng đã cắt rồi dán lên
     ảnh người gốc → ngoài vùng đồ giữ nguyên từng điểm ảnh (mặt, nền, tay) ở độ phân giải gốc.
Môi trường: ~/vton_bench/.venv_cat (có detectron2/densepose vendored trong catvton_src). Đường dẫn chỉnh bằng biến môi trường VTON_BENCH.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))  # thư mục gốc repo → services.envload
from services.envload import load_env, repo_path  # noqa: E402

load_env()  # .env gốc repo: VTON_BENCH, VTON_UNET
BENCH = repo_path(os.environ.get("VTON_BENCH") or "~/vton_bench")
sys.path.insert(0, f"{BENCH}/catvton_src")  # detectron2, densepose
sys.path.insert(0, f"{BENCH}/deco_src")  # decovton, thirdparty (AutoMasker)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import torch
from diffusers.image_processor import VaeImageProcessor
from PIL import Image

from decovton import DeCoVTONPipeline
from thirdparty.cloth_masker import AutoMasker
from shape_mask import shape_aware_mask

W, H = 384, 512
MASK_TYPE = {"upper": "upper", "lower": "lower", "dress": "overall"}
DEFAULT_UNET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../runs/wise_ft3/a07")


def crop_box(w, h):
    """Hộp cắt giữa theo tỉ lệ W:H (giống resize_and_crop của CatVTON)."""
    if w / h < W / H:
        nw, nh = w, w * H // W
    else:
        nw, nh = h * W // H, h
    return ((w - nw) // 2, (h - nh) // 2, (w + nw) // 2, (h + nh) // 2)


def pad_cloth(im):
    w, h = im.size
    nw, nh = (w * H // h, H) if w / h < W / H else (W, h * W // w)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    canvas.paste(im.resize((nw, nh), Image.LANCZOS), ((W - nw) // 2, (H - nh) // 2))
    return canvas


class TryOn:
    def __init__(self, device="cuda", steps=10, guidance=2.5, shape_model=False, unet_dir=repo_path(os.environ.get("VTON_UNET") or DEFAULT_UNET)):
        """unet_dir: thư mục ckpt fine-tune (chứa unet/); None = ckpt gốc DressCode-512 (chỉ để so sánh).
        Mặc định: ckpt của đồ án = ft3 (ft2 + trộn ~25% DressCode khi train) trộn trọng số với ckpt gốc, α = 0,7 (PROJECT_STATUS mục 38)."""
        self.dev, self.steps, self.guidance = device, steps, guidance
        self.masker = AutoMasker(densepose_ckpt=f"{BENCH}/cat_ckpt/DensePose", schp_ckpt=f"{BENCH}/cat_ckpt/SCHP", device=device)
        ckpt = dict(base_model_path=unet_dir) if unet_dir else dict(hf_repo="levinna/DeCo-VTON", subfolder="DressCode-512/unet")
        self.pipe = DeCoVTONPipeline.from_vton_checkpoint(**ckpt, torch_dtype=torch.bfloat16).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.vproc = VaeImageProcessor(vae_scale_factor=8)
        self.mproc = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True)
        self.shape = None
        if shape_model:
            from garment_shape import GarmentShape
            self.shape = GarmentShape(device)

    @torch.no_grad()
    def count_people(self, person):
        """Số người detectron2/DensePose thấy (điểm ≥ 0,8, khung ≥ 5% diện tích — bỏ người qua đường nhỏ ở hậu cảnh) trong vùng ảnh
        sẽ được thử đồ (đã cắt 3:4) — để từ chối ảnh không có người hoặc nhiều người (AutoMasker chỉ lấy người đầu tiên → ảnh nhiều
        người cho kết quả sai mà không báo lỗi). Là lưới an toàn, không bắt hết (results/tryon_input_check.json)."""
        p512 = person.crop(crop_box(*person.size)).resize((W, H), Image.LANCZOS)
        img = np.asarray(p512)[:, :, ::-1].copy()  # predictor nhận BGR
        boxes = self.masker.densepose_processor.predictor(img)["instances"].pred_boxes.area()
        return int((boxes >= 0.05 * W * H).sum())

    @torch.no_grad()
    def __call__(self, person, cloth, category, kind=None, hem=None, shape_mask=False, repaint=True, seed=42):
        """person, cloth: PIL RGB. kind: pants|skirt|dress, hem: mini|knee|midi|maxi (None → tự đoán bằng SigLIP).
        Trả (ảnh kết quả PIL cùng kích thước ảnh người gốc, info dict)."""
        assert category in MASK_TYPE, category
        t = {}
        t0 = time.time()
        box = crop_box(*person.size)
        p512 = person.crop(box).resize((W, H), Image.LANCZOS)
        c512 = pad_cloth(cloth)
        if shape_mask and category != "upper" and hem is None and self.shape is not None:
            kind, hem, _ = self.shape(cloth, category)
        r = self.masker(p512, MASK_TYPE[category])
        base = np.array(r["mask"])
        mask = shape_aware_mask(base, r["densepose"], category, kind, hem) if shape_mask else base
        torch.cuda.synchronize(); t["mask_s"] = time.time() - t0

        t1 = time.time()
        pt = self.vproc.preprocess(p512, H, W).to(self.dev, torch.bfloat16)
        ct = self.vproc.preprocess(c512, H, W).to(self.dev, torch.bfloat16)
        mt = self.mproc.preprocess(Image.fromarray(mask), H, W).to(self.dev, torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = self.pipe(condition_image=torch.cat([pt * (mt < 0.5), ct], dim=2), mask=mt, num_inference_steps=self.steps,
                            guidance_scale=self.guidance, generator=torch.Generator(device=self.dev).manual_seed(seed),
                            output_type="pil")[0][0]
        torch.cuda.synchronize(); t["gen_s"] = time.time() - t1

        out = gen if not repaint else self.paste_back(person, box, gen, mask)
        t["total_s"] = time.time() - t0
        return out, dict(t, kind=kind, hem=hem, mask=Image.fromarray(mask), gen512=gen)

    @staticmethod
    def paste_back(person, box, gen, mask):
        """Dán vùng mask (nới 2%, làm mềm) của ảnh sinh lên ảnh người GỐC; ngoài vùng đó giữ nguyên ảnh gốc."""
        bw, bh = box[2] - box[0], box[3] - box[1]
        k = max(3, W // 50) | 1
        m = cv2.dilate((mask > 127).astype(np.uint8) * 255, np.ones((k, k), np.uint8))
        m = cv2.GaussianBlur(m, (2 * k + 1, 2 * k + 1), 0)
        m = cv2.resize(m, (bw, bh), interpolation=cv2.INTER_LINEAR)[..., None].astype(np.float32) / 255
        g = np.asarray(gen.resize((bw, bh), Image.LANCZOS), dtype=np.float32)
        out = np.asarray(person.convert("RGB")).copy()
        x0, y0 = box[0], box[1]
        crop = out[y0:y0 + bh, x0:x0 + bw].astype(np.float32)
        out[y0:y0 + bh, x0:x0 + bw] = (g * m + crop * (1 - m)).round().clip(0, 255).astype(np.uint8)
        return Image.fromarray(out)
