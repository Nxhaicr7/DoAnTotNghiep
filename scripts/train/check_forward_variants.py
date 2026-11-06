"""Kiểm tra forward của train_deco.py có khớp cách ckpt DeCo được train không (no_grad, local 8 GB).
Cùng cách dựng đầu vào/loss như train_deco.py (DREAM tắt, không aug). So loss có đồ vs bỏ đồ, DressCode vs crawl, orig vs ft2."""
VARIANTS = ["ours", "drop", "noisy0", "cond0", "cleanNoisy"]
import json, os, random, sys
sys.path.insert(0, os.path.expanduser("~/vton_bench/deco_src"))
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from decovton.attn_processor import SkipAttnProcessor
from decovton.utils import init_adapter

REPO = "/home/nxhai/Downloads/DoAnTotNghiep"
W, H = 384, 512
dev = "cuda"
TS = [300, 500, 700]
N = int(os.environ.get("N", 150))


def load_img(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS), np.float32) / 127.5 - 1).permute(2, 0, 1)


def load_mask(p):
    return torch.from_numpy((np.asarray(Image.open(p).convert("L").resize((W, H), Image.NEAREST)) > 127).astype(np.float32))[None]


samples = {"dresscode": [], "crawl": []}
dc = f"{REPO}/compare_data/dc/catvton"
for l in open(f"{REPO}/compare_data/dc/pairs.txt"):
    p, c, cat = l.split()
    samples["dresscode"].append((f"{dc}/{cat}/images/{p}", f"{dc}/{cat}/images/{c}", f"{dc}/{cat}/agnostic_masks/{p[:-4]}.png"))
random.seed(0)
random.shuffle(samples["dresscode"])
samples["dresscode"] = samples["dresscode"][:N]
tr = [] and [json.loads(l) for l in open(f"{REPO}/train_data/deco512/index_train.jsonl")]
for t in []:
    d = f"{REPO}/train_data/deco512/{t['key']}"
    samples["crawl"].append((f"{d}/person.jpg", f"{d}/cloth.jpg", f"{d}/mask.png"))

vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(dev, torch.bfloat16)
sf = vae.config.scaling_factor
ab_all = DDPMScheduler.from_pretrained("stable-diffusion-v1-5/stable-diffusion-inpainting", subfolder="scheduler").alphas_cumprod.to(dev)

# mã hoá trước (dùng chung cho mọi ckpt), latent sample cố định seed
enc = {}
g = torch.Generator(dev).manual_seed(0)
with torch.no_grad():
    for k, lst in [("dresscode", samples["dresscode"])]:
        enc[k] = []
        for pp, cp, mp in lst:
            person, cloth, mask = load_img(pp)[None].to(dev), load_img(cp)[None].to(dev), load_mask(mp)[None].to(dev)
            e = lambda x: (vae.encode(x.to(torch.bfloat16)).latent_dist.sample(generator=g) * sf).float()
            enc[k].append((e(person), e(cloth), e(person * (mask < 0.5)), mask))
del vae; torch.cuda.empty_cache()

ckpts = {"orig": dict(pretrained_model_name_or_path="levinna/DeCo-VTON", subfolder="DressCode-512/unet"),
         "ft2": dict(pretrained_model_name_or_path=f"{REPO}/runs/ft2/final", subfolder="unet")}
res = {}
for name, kw in ckpts.items():
    unet = UNet2DConditionModel.from_pretrained(**kw, torch_dtype=torch.bfloat16).to(dev).eval()
    init_adapter(unet, cross_attn_cls=SkipAttnProcessor)
    for k, lst in [("dresscode", enc["dresscode"])]:
        for keep in VARIANTS:
            full, inmask = [], []
            for i, (zp, zg, zm, mask) in enumerate(lst):
                for t_ in TS:
                    gg = torch.Generator(dev).manual_seed(i * 1000 + t_)
                    ep = torch.randn(zp.shape, generator=gg, device=dev); eg = torch.randn(zg.shape, generator=gg, device=dev)
                    t = torch.tensor([t_], device=dev); ab = ab_all[t].view(1, 1, 1, 1)
                    # ---- giống hệt train_deco.py ----
                    h = zp.shape[2]
                    zt_p = ab.sqrt() * zp + (1 - ab).sqrt() * ep
                    zt_g = {"ours": ab.sqrt() * zg + (1 - ab).sqrt() * eg, "drop": 0 * zg, "noisy0": 0 * zg, "cond0": ab.sqrt() * zg + (1 - ab).sqrt() * eg,
                            "cleanNoisy": zg}[keep]
                    zg_c = {"ours": zg, "drop": 0 * zg, "noisy0": zg, "cond0": 0 * zg, "cleanNoisy": zg}[keep]
                    ml = F.interpolate(mask, size=(h, zp.shape[3]), mode="nearest")
                    ml2 = torch.cat([ml, torch.zeros_like(ml)], 2)
                    x = torch.cat([torch.cat([zt_p, zt_g], 2), ml2, torch.cat([zm, zg_c], 2)], 1)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = unet(x, t, encoder_hidden_states=None, return_dict=False)[0].float()[:, :, :h]
                    se = (pred - ep) ** 2
                    full.append((t_, se.mean().item()))
                    inmask.append((t_, (se * ml).sum().item() / (ml.sum().item() * 4 + 1e-6)))
            res[(name, k, keep)] = (full, inmask)
            f = np.mean([v for _, v in full]); m = np.mean([v for _, v in inmask])
            per_t = " ".join(f"t{t_}:{np.mean([v for tt, v in inmask if tt == t_]):.4f}" for t_ in TS)
            print(f"{name:5s} {k:9s} {keep:10s}  loss toàn nửa người {f:.4f} | trong mask {m:.4f}  [{per_t}]", flush=True)
    del unet; torch.cuda.empty_cache()
