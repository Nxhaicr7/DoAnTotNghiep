"""Đo Mobile-VTON trên ảnh DressCode (chỉ áo — model chỉ học áo). Không có tiền xử lý mask/pose; mô tả chữ món đồ lấy
sẵn (dc_descriptions.txt, coi như tính trước cho từng sản phẩm). CFG 2.5, seed 42.
Chạy: .venv/bin/python e2e_mobile.py --ckpt mv_ckpt/checkpoint --list bench_dc60.jsonl --out res/e2e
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
ap.add_argument("--ckpt", required=True); ap.add_argument("--list", required=True); ap.add_argument("--out", required=True)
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

T = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
proc = AutoImageProcessor.from_pretrained(f"{ck}/image_encoder")
pipe.set_progress_bar_config(disable=True)
items = [json.loads(l) for l in open(args.list) if json.loads(l)["category"] == "upper"]
sync = torch.cuda.synchronize


def one(it, res, steps, out):
    W, H = (768, 1024) if res == 1024 else (384, 512)
    sync(); t0 = time.time()
    cloth_pil = Image.open(it["cloth"]).convert("RGB")
    pimg = Image.open(it["person"]).convert("RGB"); w0, h0 = pimg.size
    if w0 / h0 > 3 / 4: nw = int(h0 * 3 / 4); pimg = pimg.crop(((w0 - nw) // 2, 0, (w0 - nw) // 2 + nw, h0))
    else: nh = int(w0 * 4 / 3); pimg = pimg.crop((0, (h0 - nh) // 2, w0, (h0 - nh) // 2 + nh))
    person = T(pimg.resize((W, H)))[None].to(dev)
    cloth = T(cloth_pil.resize((W, H)))[None].to(dev)
    ip = proc(images=cloth_pil, return_tensors="pt").pixel_values.to(dev)
    prompt = "Replace the upper body with " + " ".join(it["desc"].split()[1:])
    with torch.no_grad(), torch.autocast("cuda", dtype=dt):
        pe, npe, ppe, nppe = pipe.encode_prompt(prompt=[prompt], prompt_2=[prompt], num_images_per_prompt=1,
                                                do_classifier_free_guidance=True, negative_prompt=[NEG], device=dev)
        pec, npec, _, _ = pipe.encode_prompt(prompt=[it["desc"]], prompt_2=[it["desc"]], num_images_per_prompt=1,
                                             do_classifier_free_guidance=False, negative_prompt=[NEG], device=dev)
        img = pipe(prompt_embeds=pe, negative_prompt_embeds=npe, pooled_prompt_embeds=ppe,
                   negative_pooled_prompt_embeds=nppe, num_inference_steps=steps,
                   generator=torch.Generator(device=dev).manual_seed(42), height=H, width=W, guidance_scale=2.5,
                   text_embeds_cloth=pec, negative_text_embeds_cloth=npec, cloth=cloth, image=(person + 1) / 2,
                   ip_adapter_image=ip, device=dev)[0][0]
    sync(); t1 = time.time()
    img.save(f"{out}/{it['name']}", quality=95)
    return t1 - t0


for res, steps in [tuple(map(int, c.split(":"))) for c in os.environ.get("CONFIGS", "1024:28,1024:14,1024:8").split(",")]:  # 512: lỗi kích thước (model cố định 1024)
    out = f"{args.out}/mobile_{res}_s{steps}"; os.makedirs(out, exist_ok=True)
    one(items[0], res, steps, out)
    torch.cuda.reset_peak_memory_stats()
    log = open(f"{out}/log.jsonl", "w")
    for it in items:
        gen = one(it, res, steps, out)
        log.write(json.dumps(dict(name=it["name"], category=it["category"], pre=0.0, gen=round(gen, 3))) + "\n")
    json.dump(dict(model="mobile-vton", res=res, steps=steps, peak_alloc_gb=torch.cuda.max_memory_allocated() / 1e9,
                   peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9), open(f"{out}/vram.json", "w"))
    print("xong", out, flush=True)
