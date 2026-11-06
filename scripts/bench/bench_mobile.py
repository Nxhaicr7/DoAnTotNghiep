"""[Chạy trong ~/vton_bench: cần mvrepo/ (git tmllab/2026_CVPR_Mobile-VTON) + mv_ckpt/ (HF FlashStight/Mobile-VTON)] Đo tốc độ + VRAM Mobile-VTON trên GPU (giống inference.py gốc: 1024x768, bf16, CFG 2.5, scheduler shift 3.0).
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
ap.add_argument("--n", type=int, default=5)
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
im = open(f"{args.data}/test_pairs.txt").readline().split()[0]
desc = dict(l.strip().split(": ", 1) for l in open("mvrepo/txt_files/image_descriptions.txt") if ": " in l)[im]
T = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
proc = AutoImageProcessor.from_pretrained(f"{ck}/image_encoder")
cloth_pil = Image.open(f"{args.data}/test/cloth/{im}")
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
res = dict(gpu=torch.cuda.get_device_name(0), sample=im, params_M=n_par, runs={})
for steps in args.steps:
    run(steps)  # warm-up
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(args.n):
        t = time.time(); img = run(steps); torch.cuda.synchronize(); ts.append(time.time() - t)
    img.save(f"{args.out}/{im[:-4]}_s{steps}.jpg", quality=95)
    res["runs"][steps] = dict(sec_mean=sum(ts) / len(ts), sec_all=ts, peak_alloc_GB=torch.cuda.max_memory_allocated() / 1e9)
    print(steps, res["runs"][steps], flush=True)
json.dump(res, open(f"{args.out}/bench.json", "w"), indent=1)
print(json.dumps(n_par))
