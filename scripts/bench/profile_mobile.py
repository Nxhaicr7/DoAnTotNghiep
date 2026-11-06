"""[Đo thời gian GarmentNet/TryonNet + thử bỏ GarmentNet, mẫu unpaired] Đo tốc độ + VRAM Mobile-VTON trên GPU (giống inference.py gốc: 1024x768, bf16, CFG 2.5, scheduler shift 3.0).
Chạy: .venv/bin/python bench_mobile.py --ckpt mv_ckpt/checkpoint --data <zalando-hd-resized> --out out_mobile
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "mvrepo"))
import torch
from PIL import Image
from torchvision import transforms
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.autoencoders import AutoencoderKL
from transformers import AutoImageProcessor, AutoModel, CLIPTextModelWithProjection, CLIPTokenizer
from Mobile_VTON.models.autoencoders.vae import Decoder
from Mobile_VTON.models.unets.unet_2d_condition_tryon import UNet2DConditionModel as Unet_Tryon
from Mobile_VTON.models.unets.unet_2d_condition_garment import UNet2DConditionModel as Unet_Garment
from Mobile_VTON.pipelines.tryon_pipeline_full_cat import T2IMobilePipelineV1_3_NotLoadingT5_Decoder as TryonPipeline

NEG = ("deformed, distorted, disfigured, poorly drawn, bad anatomy, wrong anatomy, extra limb, missing limb, floating "
       "limbs, mutated hands and fingers, disconnected limbs, mutation, mutated, ugly, disgusting, blurry, amputation, NSFW")

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, nargs="+", default=[28, 14])
ap.add_argument("--n", type=int, default=3)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
dev, dt, ck = torch.device("cuda"), torch.bfloat16, args.ckpt

tok1 = CLIPTokenizer.from_pretrained(ck, subfolder="tokenizer"); tok2 = CLIPTokenizer.from_pretrained(ck, subfolder="tokenizer_2")
te1 = CLIPTextModelWithProjection.from_pretrained(ck, subfolder="text_encoder")
te2 = CLIPTextModelWithProjection.from_pretrained(ck, subfolder="text_encoder_2")
vae = AutoencoderKL.from_pretrained(ck, subfolder="vae")
vd = Decoder(**json.load(open(f"{ck}/vae_decoder/decoder.json")))
vd.load_state_dict(torch.load(f"{ck}/vae_decoder/decoder.pt", map_location="cpu"), strict=True)
enc = AutoModel.from_pretrained(ck, subfolder="image_encoder")
den = Unet_Tryon.from_pretrained(ck, subfolder="denoiser"); deng = Unet_Garment.from_pretrained(ck, subfolder="denoiser_garment")
for m in [vae, te1, te2, den, deng, enc]:
    m.to(dev, dtype=dt).eval().requires_grad_(False)
vd.to(dev, dtype=torch.float32).eval().requires_grad_(False)
n_par = {k: sum(p.numel() for p in m.parameters()) / 1e6 for k, m in
         dict(tryon=den, garment=deng, dinov2=enc, clip_l=te1, clip_g=te2, vae=vae, vae_decoder=vd).items()}
pipe = TryonPipeline(vae=vae, vae_decoder=vd, scheduler=FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0),
                     tokenizer=tok1, tokenizer_2=tok2, text_encoder=te1, text_encoder_2=te2, image_encoder=enc,
                     denoiser=den, denoiser_garment=deng)

# mẫu thật đầu tiên của VITON-HD test (paired)
im, cn = open(f"{args.data}/test_pairs.txt").readline().split()  # UNPAIRED: áo khác áo người đang mặc
desc = dict(l.strip().split(": ", 1) for l in open("mvrepo/txt_files/image_descriptions.txt") if ": " in l)[cn]
T = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
proc = AutoImageProcessor.from_pretrained(f"{ck}/image_encoder")
cloth_pil = Image.open(f"{args.data}/test/cloth/{cn}")
person = T(Image.open(f"{args.data}/test/image/{im}").resize((768, 1024)))[None].to(dev)
cloth = T(cloth_pil)[None].to(dev)
ip = proc(images=cloth_pil, return_tensors="pt").pixel_values.to(dev)
prompt, prompt_c = "Replace the upper body with " + " ".join(desc.split()[1:]), desc


def run(steps):
    with torch.no_grad(), torch.autocast("cuda", dtype=dt):
        pe, npe, ppe, nppe = pipe.encode_prompt(prompt=[prompt], prompt_2=[prompt], num_images_per_prompt=1,
                                                do_classifier_free_guidance=True, negative_prompt=[NEG], device=dev)
        pec, npec, _, _ = pipe.encode_prompt(prompt=[prompt_c], prompt_2=[prompt_c], num_images_per_prompt=1,
                                             do_classifier_free_guidance=False, negative_prompt=[NEG], device=dev)
        return pipe(prompt_embeds=pe, negative_prompt_embeds=npe, pooled_prompt_embeds=ppe,
                    negative_pooled_prompt_embeds=nppe, num_inference_steps=steps,
                    generator=torch.Generator(device=dev).manual_seed(42), height=1024, width=768, guidance_scale=2.5,
                    text_embeds_cloth=pec, negative_text_embeds_cloth=npec, cloth=cloth, image=(person + 1) / 2,
                    ip_adapter_image=ip, device=dev)[0][0]



pipe.set_progress_bar_config(disable=True)
import torch.nn as nn
# 1) Đo thời gian từng mạng trong vòng lặp bằng CUDA event
stats = {"garment": [], "tryon": []}
def timed(mod, key):
    f = mod.forward
    def w(*a, **k):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); o = f(*a, **k); e.record(); torch.cuda.synchronize(); stats[key].append(s.elapsed_time(e)); return o
    mod.forward = w
timed(deng, "garment"); timed(den, "tryon")
run(28); [v.clear() for v in stats.values()]
t = time.time(); img_full = run(28); torch.cuda.synchronize(); tot = time.time() - t
g, tr = sum(stats["garment"]) / 1000, sum(stats["tryon"]) / 1000
print(f"tong {tot:.2f}s | GarmentNet {g:.2f}s ({len(stats['garment'])} lan goi, {100*g/tot:.0f}%) | TryonNet {tr:.2f}s ({len(stats['tryon'])} lan, {100*tr/tot:.0f}%) | con lai {tot-g-tr:.2f}s")
img_full.save(f"{args.out}/{im[:-4]}_unpaired_full.jpg", quality=95)
# 2) Thử bỏ GarmentNet: thay đặc trưng của nó bằng 0 -> xem ảnh có còn đúng áo không
gf = deng.forward
def zero(*a, **k):
    o = gf(*a, **k); return o[0], tuple(torch.zeros_like(x) for x in o[1])
deng.forward = zero
img_zero = run(28); img_zero.save(f"{args.out}/{im[:-4]}_unpaired_no_garmentnet.jpg", quality=95)
import numpy as np
a, b = np.asarray(img_full, dtype=np.float32), np.asarray(img_zero, dtype=np.float32)
print("lech TB anh day du vs bo GarmentNet:", round(float(np.abs(a-b).mean()), 2), "/255")
