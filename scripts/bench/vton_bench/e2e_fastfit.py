"""Đo đầu-cuối FastFit-SR-1024 trên ảnh DressCode (bench_dc60.jsonl), đúng tiền xử lý demo tác giả (giống
scripts/vast/wild_fastfit.py): DWPose (CPU như demo) + DensePose + SCHP lip/atr → cloth_agnostic_mask → sinh ảnh.
Chạy trong ~/vton_bench/fastfit_src bằng ../.venv_ff:  python ../e2e_fastfit.py ../bench_dc60.jsonl ../res/e2e
"""
import json, os, sys, time

sys.path.insert(0, os.getcwd())
import numpy as np
import torch
from PIL import Image
from module.pipeline_fastfit import FastFitPipeline
from parse_utils import DWposeDetector, DensePose, SCHP, cloth_agnostic_mask

lst, root = sys.argv[1], sys.argv[2]
CONFIGS = [(1024, 20), (1024, 10)]  # FastFit-SR-1024: chỉ có checkpoint 1024
PART = {"upper": "upper", "lower": "lower", "dress": "overall"}
SIZE = (768, 1024)
U = "Models/Human-Toolkit"
items = [json.loads(l) for l in open(lst)]
dwpose = DWposeDetector(pretrained_model_name_or_path=f"{U}/DWPose", device="cpu")
densepose = DensePose(model_path=f"{U}/DensePose", device="cuda")
schp_lip = SCHP(ckpt_path=f"{U}/SCHP/schp-lip.pth", device="cuda")
schp_atr = SCHP(ckpt_path=f"{U}/SCHP/schp-atr.pth", device="cuda")
pipe = FastFitPipeline(base_model_path="Models/FastFit-SR-1024", device="cuda", mixed_precision="bf16", allow_tf32=True)
sync = torch.cuda.synchronize


def one(it, steps, out):
    sync(); t0 = time.time()
    person = Image.open(it["person"]).convert("RGB").resize(SIZE, Image.LANCZOS)
    cloth = Image.open(it["cloth"]).convert("RGB").resize(SIZE, Image.LANCZOS)
    pose = dwpose(person)
    mask = cloth_agnostic_mask(np.array(densepose(person)), np.array(schp_lip(person)), np.array(schp_atr(person)),
                               part=PART[it["category"]])
    sync(); t1 = time.time()
    with torch.no_grad():
        img = pipe(person=person, mask=mask, ref_images=[cloth], ref_labels=[PART[it["category"]]], ref_attention_masks=[1],
                   pose=pose, num_inference_steps=steps, guidance_scale=2.5,
                   generator=torch.Generator(device="cuda").manual_seed(42), return_pil=True)[0]
    sync(); t2 = time.time()
    img.save(f"{out}/{it['name']}", quality=95)
    return t1 - t0, t2 - t1


for res, steps in CONFIGS:
    out = f"{root}/fastfit_{res}_s{steps}"; os.makedirs(out, exist_ok=True)
    one(items[0], steps, out)
    torch.cuda.reset_peak_memory_stats()
    log = open(f"{out}/log.jsonl", "w")
    for it in items:
        pre, gen = one(it, steps, out)
        log.write(json.dumps(dict(name=it["name"], category=it["category"], pre=round(pre, 3), gen=round(gen, 3))) + "\n")
    json.dump(dict(model="fastfit-sr-1024", res=res, steps=steps, peak_alloc_gb=torch.cuda.max_memory_allocated() / 1e9,
                   peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9), open(f"{out}/vram.json", "w"))
    print("xong", out, flush=True)
