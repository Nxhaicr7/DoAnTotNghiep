"""Thử đồ ảo bằng DeCo-VTON (512×384, 10 bước, CFG 2,5) với UNet đã fine-tune trên ảnh shop thời trang châu Á.

Các bước:
  1. cắt giữa ảnh người về tỉ lệ 3:4 rồi thu về 384×512; ảnh sản phẩm thu nhỏ và đệm nền trắng;
  2. AutoMasker (DensePose + SCHP) tạo mask vùng đồ đang mặc; với quần dài thì cộng thêm vùng theo dáng quần dài (shape_mask.py);
  3. DeCo-VTON sinh ảnh 384×512;
  4. chỉ lấy vùng mask của ảnh sinh, phóng về độ phân giải gốc rồi dán lên ảnh người, phần còn lại (mặt, tay, nền) giữ nguyên.
Code DeCo-VTON và CatVTON (detectron2, densepose, AutoMasker) nằm ngoài repo, đường dẫn đặt bằng VTON_BENCH.
"""
import os
import sys
import time

from dotenv import dotenv_values

HERE = os.path.dirname(os.path.abspath(__file__))
for _k, _v in dotenv_values(os.path.join(HERE, ".env")).items():
    if _v:
        os.environ[_k] = _v


def local_path(p):
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.join(HERE, p)


BENCH = local_path(os.environ.get("VTON_BENCH") or "~/vton_bench")
sys.path.insert(0, f"{BENCH}/catvton_src")  # detectron2, densepose
sys.path.insert(0, f"{BENCH}/deco_src")  # decovton, thirdparty (AutoMasker)
sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from diffusers.image_processor import VaeImageProcessor  # noqa: E402
from PIL import Image  # noqa: E402

from decovton import DeCoVTONPipeline  # noqa: E402
from thirdparty.cloth_masker import AutoMasker  # noqa: E402
from shape_mask import shape_aware_mask  # noqa: E402

W, H = 384, 512
MASK_TYPE = {"upper": "upper", "lower": "lower", "dress": "overall"}  # dress chỉ dùng khi chuẩn bị dữ liệu train
DEFAULT_UNET = local_path(os.environ.get("VTON_UNET") or "models/tryon-unet")


def crop_box(w, h):
    """Hộp cắt giữa ảnh theo tỉ lệ W:H."""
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
    def __init__(self, device="cuda", steps=10, guidance=2.5, unet_dir=DEFAULT_UNET):
        """unet_dir: thư mục chứa unet/ đã fine-tune; None thì dùng checkpoint gốc DressCode-512 của DeCo-VTON."""
        self.dev, self.steps, self.guidance = device, steps, guidance
        self.masker = AutoMasker(densepose_ckpt=f"{BENCH}/cat_ckpt/DensePose", schp_ckpt=f"{BENCH}/cat_ckpt/SCHP", device=device)
        ckpt = dict(base_model_path=unet_dir) if unet_dir else dict(hf_repo="levinna/DeCo-VTON", subfolder="DressCode-512/unet")
        self.pipe = DeCoVTONPipeline.from_vton_checkpoint(**ckpt, torch_dtype=torch.bfloat16).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.vproc = VaeImageProcessor(vae_scale_factor=8)
        self.mproc = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True)
        self.shape = None  # script đánh giá có thể gán bộ đoán kind/hem từ ảnh sản phẩm

    @torch.no_grad()
    def count_people(self, person):
        """Đếm người trong vùng ảnh sẽ thử đồ (DensePose, điểm ≥ 0,8, bỏ người nhỏ hơn 5% diện tích như người qua đường).
        AutoMasker chỉ lấy người đầu tiên nên ảnh nhiều người sẽ ra kết quả sai; đây là kiểm tra an toàn, không bắt được hết."""
        p512 = person.crop(crop_box(*person.size)).resize((W, H), Image.LANCZOS)
        img = np.asarray(p512)[:, :, ::-1].copy()  # predictor nhận BGR
        boxes = self.masker.densepose_processor.predictor(img)["instances"].pred_boxes.area()
        return int((boxes >= 0.05 * W * H).sum())

    @torch.no_grad()
    def __call__(self, person, cloth, category, kind=None, hem=None, shape_mask=False, repaint=True, seed=42):
        """person, cloth: ảnh PIL RGB. kind: pants|skirt|dress, hem: mini|knee|midi|maxi (dùng cho shape_mask).
        Trả về (ảnh kết quả cùng kích thước ảnh người, dict thông tin và thời gian)."""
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
        """Dán vùng mask (nới 2%, làm mềm mép) của ảnh sinh lên ảnh người gốc."""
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
