"""Đo đầu-cuối CatVTON-mix trên ảnh DressCode (bench_dc60.jsonl): tiền xử lý AutoMasker (DensePose+SCHP) + sinh ảnh.
Lưu ảnh ra + mask (mask dùng lại cho DeCo-VTON — cùng thuật toán). Mỗi cấu hình: 1 lần khởi động, VRAM đỉnh reset riêng.
Chạy trong ~/vton_bench bằng .venv_cat:  python e2e_catvton.py bench_dc60.jsonl res/e2e
"""
import json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "catvton_src"))
import torch
from diffusers.image_processor import VaeImageProcessor
from PIL import Image
from model.cloth_masker import AutoMasker
from model.pipeline import CatVTONPipeline
from utils import resize_and_crop, resize_and_padding

lst, root = sys.argv[1], sys.argv[2]
CONFIGS = [tuple(map(int, c.split(":"))) for c in os.environ.get("CONFIGS", "1024:20,1024:10,512:20,512:10").split(",")]
MT = {"upper": "upper", "lower": "lower", "dress": "overall"}
items = [json.loads(l) for l in open(lst)]
pipe = CatVTONPipeline(base_ckpt="sd_inp", attn_ckpt="cat_ckpt", attn_ckpt_version="mix", weight_dtype=torch.bfloat16,
                       device="cuda", skip_safety_check=True)
masker = AutoMasker(densepose_ckpt="cat_ckpt/DensePose", schp_ckpt="cat_ckpt/SCHP", device="cuda")
mproc = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True)
sync = torch.cuda.synchronize


def one(it, res, steps, out):
    W, H = (768, 1024) if res == 1024 else (384, 512)
    sync(); t0 = time.time()
    person = resize_and_crop(Image.open(it["person"]).convert("RGB"), (W, H))
    cloth = resize_and_padding(Image.open(it["cloth"]).convert("RGB"), (W, H))
    mask = masker(person, MT[it["category"]])["mask"]
    sync(); t1 = time.time()
    img = pipe(image=person, condition_image=cloth, mask=mproc.blur(mask, blur_factor=9), num_inference_steps=steps,
               guidance_scale=2.5, height=H, width=W, generator=torch.Generator(device="cuda").manual_seed(42))[0]
    sync(); t2 = time.time()
    img.save(f"{out}/{it['name']}", quality=95)
    os.makedirs(f"{root}/masks_{res}", exist_ok=True)
    mask.save(f"{root}/masks_{res}/{it['name'][:-4]}.png")
    os.makedirs(f"{root}/inputs_{res}", exist_ok=True)
    person.save(f"{root}/inputs_{res}/p_{it['name']}", quality=95); cloth.save(f"{root}/inputs_{res}/c_{it['name']}", quality=95)
    return t1 - t0, t2 - t1


for res, steps in CONFIGS:
    out = f"{root}/catvton_{res}_s{steps}"; os.makedirs(out, exist_ok=True)
    one(items[0], res, steps, out)  # khởi động
    torch.cuda.reset_peak_memory_stats()
    log = open(f"{out}/log.jsonl", "w")
    for it in items:
        pre, gen = one(it, res, steps, out)
        log.write(json.dumps(dict(name=it["name"], category=it["category"], pre=round(pre, 3), gen=round(gen, 3))) + "\n")
    json.dump(dict(model="catvton-mix", res=res, steps=steps, peak_alloc_gb=torch.cuda.max_memory_allocated() / 1e9,
                   peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9), open(f"{out}/vram.json", "w"))
    print("xong", out, flush=True)
