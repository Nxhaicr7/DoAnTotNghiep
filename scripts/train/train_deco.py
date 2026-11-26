"""Fine-tune DeCo-VTON (512×384) trên dữ liệu đã chuẩn bị bởi prep_deco_data.py. Bản phát hành DeCo KHÔNG có code train →
viết lại theo paper (arXiv 2511.18775, mục 4 + bảng 5) và pipeline suy luận chính thức (decovton/pipeline.py):
  - đầu vào 9 kênh: [z_t người ⊕ z_t đồ | mask ⊕ 0 | z_0 người-bị-che ⊕ z_0 đồ]  (⊕ = nối theo chiều cao);
  - nửa đồ được thêm nhiễu cùng lịch (cùng t, nhiễu riêng) nhưng KHÔNG tính loss (Decouple: loss chỉ trên nửa người, Eq. 6);
  - DREAM (Eq. 9–10, λ = 10): sửa đầu vào/đích bằng dự đoán stop-gradient của chính model (--dream 0 để tắt);
  - CFG: bỏ điều kiện đồ 10% (đặt 0 cả z_t đồ lẫn z_0 đồ, Eq. 4);
  - AdamW lr 1e-5 hằng, wd 1e-2, clip 1.0, bf16 — như paper. Khởi tạo từ ckpt DressCode-512 đã phát hành.
Thêm (của đồ án): tăng cường mask theo dáng đồ (ai-services/tryon-service/shape_mask.py) — với quần/đầm, xác suất --aug_p cộng thêm vùng của
một dáng ngẫu nhiên (quần/chân váy, mini→maxi). Lý do: dữ liệu cặp luôn có đồ cũ = đồ mới nên model chưa từng phải tô da/nền trong
phần mask thừa — đúng lỗi "đổi dáng" của chấm mù v2.
Chạy thử (8 GB, chỉ train attention):  python scripts/train/train_deco.py --data train_data/deco512 --out runs/smoke --steps 20 --bs 1 --trainable attn
Train thật (GPU ≥ 40 GB):              python scripts/train/train_deco.py --data train_data/deco512 --out runs/ft1 --steps 2000 --bs 16 --accum 2
"""
import argparse, json, math, os, random, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../ai-services/tryon-service"))  # shape_mask.py
sys.path.insert(0, os.path.join(os.environ.get("VTON_BENCH", os.path.expanduser("~/vton_bench")), "deco_src"))  # decovton (máy thuê: pip install -e DeCo-VTON)
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from shape_mask import HEMS, shape_aware_mask
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from decovton.attn_processor import SkipAttnProcessor
from decovton.utils import init_adapter

ap = argparse.ArgumentParser()
ap.add_argument("--data", nargs="+", required=True, help="thư mục từ prep_deco_data.py (có thể nhiều)")
ap.add_argument("--index", default="index_train.jsonl", help="file danh sách trong mỗi thư mục data (select_balanced.py)")
ap.add_argument("--out", required=True)
ap.add_argument("--init", default="levinna/DeCo-VTON", help="HF repo hoặc thư mục ckpt (chứa unet/)")
ap.add_argument("--init_subfolder", default="DressCode-512/unet")
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--dream", type=float, default=10.0, help="λ của DREAM; 0 = tắt")
ap.add_argument("--cfg_drop", type=float, default=0.1)
ap.add_argument("--aug_p", type=float, default=0.5)
ap.add_argument("--trainable", choices=["all", "attn"], default="all", help="attn = chỉ self-attention (như CatVTON) — để chạy thử 8 GB")
ap.add_argument("--save_every", type=int, default=500)
ap.add_argument("--max_items", type=int, default=0)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
dev = "cuda"


class Pairs(Dataset):
    def __init__(self, roots, index, aug_p, max_items=0):
        self.items = [(r, json.loads(l)) for r in roots for l in open(f"{r}/{index}")]
        if max_items:
            self.items = self.items[:max_items]
        self.aug_p = aug_p

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        root, it = self.items[i]
        d = f"{root}/{it['key']}"
        img = lambda f: torch.from_numpy(np.asarray(Image.open(f"{d}/{f}").convert("RGB"), np.float32) / 127.5 - 1).permute(2, 0, 1)
        mask = np.asarray(Image.open(f"{d}/mask.png").convert("L"))
        cat = it["cat"]
        if cat != "upper" and random.random() < self.aug_p:
            kind = "dress" if cat == "dress" else random.choice(["pants", "skirt"])
            mask = shape_aware_mask(mask, np.asarray(Image.open(f"{d}/dp.png")), cat, kind, random.choice(HEMS))
        m = torch.from_numpy((mask > 127).astype(np.float32))[None]
        return img("person.jpg"), img("cloth.jpg"), m


ds = Pairs(a.data, a.index, a.aug_p, a.max_items)
dl = DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True, pin_memory=True, persistent_workers=True)
print(f"{len(ds)} cặp, {len(ds) // a.bs} batch/epoch, {a.steps} bước × {a.bs}×{a.accum} = {a.steps * a.bs * a.accum / len(ds):.1f} epoch", flush=True)

vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(dev, torch.bfloat16).requires_grad_(False)
sf = vae.config.scaling_factor
sched = DDPMScheduler.from_pretrained("stable-diffusion-v1-5/stable-diffusion-inpainting", subfolder="scheduler")
ab_all = sched.alphas_cumprod.to(dev)
unet = UNet2DConditionModel.from_pretrained(a.init, subfolder=a.init_subfolder).to(dev)
init_adapter(unet, cross_attn_cls=SkipAttnProcessor)
unet.enable_gradient_checkpointing()
unet.requires_grad_(a.trainable == "all")
if a.trainable == "attn":
    for n, p in unet.named_parameters():
        if "attn1" in n:
            p.requires_grad_(True)
params = [p for p in unet.parameters() if p.requires_grad]
print(f"tham số train: {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=1e-2)

os.makedirs(a.out, exist_ok=True)
json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1)
step = 0
state = f"{a.out}/state.pt"
if os.path.exists(state):  # chạy tiếp sau khi máy dừng
    s = torch.load(state, map_location="cpu")
    unet.load_state_dict(s["unet"], strict=False); opt.load_state_dict(s["opt"]); step = s["step"]
    print("tiếp tục từ bước", step, flush=True)


def save(tag):
    unet.save_pretrained(f"{a.out}/{tag}/unet")  # dùng: TryOn(unet_dir=f"{a.out}/{tag}")
    torch.save(dict(unet={k: v for k, v in unet.state_dict().items()}, opt=opt.state_dict(), step=step), state)


def encode(x):
    return vae.encode(x.to(dev, torch.bfloat16)).latent_dist.sample() * sf


log = open(f"{a.out}/train_log.csv", "a")
unet.train()
it = iter(dl)
t0 = time.time()
torch.cuda.reset_peak_memory_stats()
while step < a.steps:
    tot = 0.0
    for _ in range(a.accum):
        try:
            person, cloth, mask = next(it)
        except StopIteration:
            it = iter(dl); person, cloth, mask = next(it)
        B = person.shape[0]
        mask = mask.to(dev)
        with torch.no_grad():
            zp, zg = encode(person), encode(cloth)
            zm = encode(person.to(dev) * (mask < 0.5))  # người đã che vùng đồ (như condition_image phần trên khi suy luận)
        zp, zg, zm = zp.float(), zg.float(), zm.float()
        h = zp.shape[2]
        t = torch.randint(0, sched.config.num_train_timesteps, (B,), device=dev)
        ab = ab_all[t].view(B, 1, 1, 1)
        ep, eg = torch.randn_like(zp), torch.randn_like(zg)
        zt_p = ab.sqrt() * zp + (1 - ab).sqrt() * ep
        zt_g = ab.sqrt() * zg + (1 - ab).sqrt() * eg
        keep = (torch.rand(B, 1, 1, 1, device=dev) >= a.cfg_drop).float()  # CFG: bỏ đồ 10%
        zt_g, zg_c = zt_g * keep, zg * keep
        ml = F.interpolate(mask, size=(h, zp.shape[3]), mode="nearest")
        ml = torch.cat([ml, torch.zeros_like(ml)], 2)
        cond = torch.cat([zm, zg_c], 2)

        def run(ztp):
            x = torch.cat([torch.cat([ztp, zt_g], 2), ml, cond], 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return unet(x, t, encoder_hidden_states=None, return_dict=False)[0].float()[:, :, :h]

        target = ep
        if a.dream > 0:  # DREAM: sửa đầu vào + đích bằng dự đoán stop-gradient
            with torch.no_grad():
                delta = ep - run(zt_p)
            w = (1 - ab) ** (a.dream / 2)
            zt_p = zt_p + (1 - ab).sqrt() * w * delta
            target = ep + w * delta
        loss = F.mse_loss(run(zt_p), target) / a.accum
        loss.backward()
        tot += loss.item()
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    step += 1
    if not math.isfinite(tot):
        raise SystemExit(f"loss NaN ở bước {step}")
    log.write(f"{step},{tot:.5f},{gn:.3f},{time.time() - t0:.1f}\n"); log.flush()
    if step % 10 == 0 or step == 1:
        print(f"bước {step}/{a.steps} loss {tot:.4f} gnorm {gn:.2f} {(time.time() - t0) / step:.2f}s/bước "
              f"VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
    if step % a.save_every == 0 and step < a.steps:
        save(f"step{step}")
save("final")
print("xong", flush=True)
