"""Đo DeCo-VTON (ckpt DressCode-1024 / DressCode-512) trên ảnh DressCode (bench_dc60.jsonl).
Mask = mask AutoMasker do e2e_catvton.py đã lưu (cùng thuật toán tiền xử lý DeCo chép từ CatVTON) → thời gian tiền xử lý
lấy từ log CatVTON; ở đây chỉ đo sinh ảnh. Tiền xử lý ảnh giống vton_datasets.py + inference.py gốc.
Chạy trong ~/vton_bench bằng .venv_deco:  python e2e_deco.py bench_dc60.jsonl res/e2e
"""
import json, os, sys, time

import torch
from diffusers.image_processor import VaeImageProcessor
from PIL import Image
from decovton import DeCoVTONPipeline

lst, root = sys.argv[1], sys.argv[2]
CONFIGS = [tuple(map(int, c.split(":"))) for c in os.environ.get("CONFIGS", "1024:20,1024:10,512:20,512:10").split(",")]
items = [json.loads(l) for l in open(lst)]
vproc = VaeImageProcessor(vae_scale_factor=8)
mproc = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True)
sync = torch.cuda.synchronize
pipes = {}


def one(pipe, it, res, steps, out):
    W, H = (768, 1024) if res == 1024 else (384, 512)
    sync(); t0 = time.time()
    person = vproc.preprocess(Image.open(f"{root}/inputs_{res}/p_{it['name']}").convert("RGB"), H, W).to("cuda", torch.bfloat16)
    cloth = vproc.preprocess(Image.open(f"{root}/inputs_{res}/c_{it['name']}").convert("RGB"), H, W).to("cuda", torch.bfloat16)
    mask = mproc.preprocess(Image.open(f"{root}/masks_{res}/{it['name'][:-4]}.png"), H, W).to("cuda", torch.bfloat16)
    cond = torch.cat([person * (mask < 0.5), cloth], dim=2)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        img = pipe(condition_image=cond, mask=mask, num_inference_steps=steps, guidance_scale=2.5,
                   generator=torch.Generator(device="cuda").manual_seed(42), output_type="pil")[0][0]
    sync(); t1 = time.time()
    img.save(f"{out}/{it['name']}", quality=95)
    return t1 - t0


for res, steps in CONFIGS:
    if res not in pipes:
        pipes.clear(); torch.cuda.empty_cache()
        pipes[res] = DeCoVTONPipeline.from_vton_checkpoint(hf_repo="levinna/DeCo-VTON", subfolder=f"DressCode-{res}/unet",
                                                           torch_dtype=torch.bfloat16).to("cuda")
        pipes[res].set_progress_bar_config(disable=True)
    pipe = pipes[res]
    out = f"{root}/deco_{res}_s{steps}"; os.makedirs(out, exist_ok=True)
    one(pipe, items[0], res, steps, out)
    torch.cuda.reset_peak_memory_stats()
    log = open(f"{out}/log.jsonl", "w")
    for it in items:
        gen = one(pipe, it, res, steps, out)
        log.write(json.dumps(dict(name=it["name"], category=it["category"], pre=None, gen=round(gen, 3))) + "\n")
    json.dump(dict(model="deco-vton", res=res, steps=steps, peak_alloc_gb=torch.cuda.max_memory_allocated() / 1e9,
                   peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9), open(f"{out}/vram.json", "w"))
    print("xong", out, flush=True)
