"""[Chạy trong ~/vton_bench: cần catvton_src/ (git Zheng-Chong/CatVTON), cat_ckpt/ (mix-48k-1024), sd_inp/ (booksforcharlie/stable-diffusion-inpainting)] Đo tốc độ + VRAM CatVTON (ckpt mix 1024x768, bf16, CFG 2.5) trên CÙNG GPU và CÙNG mẫu với bench_mobile.py."""
import json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "catvton_src"))
import torch
from PIL import Image
from model.pipeline import CatVTONPipeline

data, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
pipe = CatVTONPipeline(base_ckpt="sd_inp", attn_ckpt="cat_ckpt", attn_ckpt_version="mix", weight_dtype=torch.bfloat16,
                       device="cuda", skip_safety_check=True)
im = open(f"{data}/test_pairs.txt").readline().split()[0]
person = Image.open(f"{data}/test/image/{im}").convert("RGB").resize((768, 1024))
cloth = Image.open(f"{data}/test/cloth/{im}").convert("RGB").resize((768, 1024))
mask = Image.open(f"{data}/test/agnostic-mask/{im[:-4]}_mask.png").convert("L").resize((768, 1024))


def run(steps):
    return pipe(image=person, condition_image=cloth, mask=mask, num_inference_steps=steps, guidance_scale=2.5,
                height=1024, width=768, generator=torch.Generator(device="cuda").manual_seed(42))[0]


res = dict(gpu=torch.cuda.get_device_name(0), sample=im, runs={})
for steps in [50, 28, 20]:
    run(steps)  # warm-up
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(5):
        t = time.time(); img = run(steps); torch.cuda.synchronize(); ts.append(time.time() - t)
    img.save(f"{out}/{im[:-4]}_s{steps}.jpg", quality=95)
    res["runs"][steps] = dict(sec_mean=sum(ts) / len(ts), sec_all=ts, peak_alloc_GB=torch.cuda.max_memory_allocated() / 1e9)
    print(steps, round(res["runs"][steps]["sec_mean"], 2), "s", round(res["runs"][steps]["peak_alloc_GB"], 2), "GB", flush=True)
json.dump(res, open(f"{out}/bench.json", "w"), indent=1)
