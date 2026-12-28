"""Fine-tune SigLIP2 cho tìm kiếm song ngữ, chạy LOCAL (RTX 4060 8 GB).

Ý tưởng (kiểu LiT — locked-image tuning): KHOÁ bộ mã hoá ảnh, chỉ học bộ mã hoá chữ bằng LoRA.
  - Khoảng cách chính đo được là ở phía CHỮ (tiếng Việt: R@10 ~36% so với tiếng Anh ~80%), ảnh sản phẩm thì model đã hiểu tốt.
  - Ảnh không đổi → mã hoá ảnh MỘT lần rồi lưu cache; mỗi bước chỉ chạy bộ mã hoá chữ → batch lớn (sigmoid loss cần
    nhiều cặp âm) vừa 8 GB, train vài phút. Vector ảnh của catalog trên web cũng không phải tính lại khi đổi model chữ.
Loss = sigmoid loss của SigLIP; cặp dương = cùng group (cùng sản phẩm), còn lại là âm.
Mỗi epoch đo R@K trên các bộ --val (định dạng eval_vn.jsonl), lưu LoRA tốt nhất theo R@10 q_short của bộ val ĐẦU TIÊN.
Cuối cùng gộp LoRA vào model và lưu ở <out>/merged (dùng thẳng với scripts/siglip_vn_eval.py --model <out>/merged).
"""
import argparse
import json
import os
import random

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoModel, AutoProcessor


def embed(x):
    return F.normalize((x if torch.is_tensor(x) else x.pooler_output).float(), dim=-1)


def texts_of(r, lang):
    if lang == "en":  # ablation: chỉ H&M tiếng Anh (kế hoạch gốc)
        return [r["en_long"], r["en_short"]]
    if "texts" in r:  # shop VN: [tên, tên + mô tả]
        return r["texts"]
    return [r["en_long"], r["en_short"], r["vi_short"], f"{r['vi_short']}. {r['vi_desc']}"]  # H&M song ngữ


@torch.no_grad()
def image_cache(model, proc, paths, file, batch=64):
    cache = torch.load(file) if os.path.exists(file) else {}
    todo = sorted(set(paths) - cache.keys())
    for i in range(0, len(todo), batch):
        b = todo[i:i + batch]
        px = proc(images=[Image.open(p).convert("RGB") for p in b], return_tensors="pt")["pixel_values"]
        e = embed(model.get_image_features(pixel_values=px.cuda().half())).half().cpu()
        cache.update(zip(b, e))
        if i % (batch * 50) == 0:
            print(f"mã hoá ảnh {i + len(b)}/{len(todo)}", flush=True)
    if todo:
        torch.save(cache, file)
    return cache


@torch.no_grad()
def evaluate(model, tok, rows, cache):
    img = torch.stack([cache[r["image"]] for r in rows]).cuda().float()
    out = {}
    for q in ("q_short", "q_long"):
        t = torch.cat([embed(model.get_text_features(input_ids=tok([r[q] for r in rows[i:i + 256]])))
                       for i in range(0, len(rows), 256)])
        sim = t @ img.T
        rank = (sim > sim.diag().unsqueeze(1)).sum(1)
        out[q] = {f"R@{k}": round((rank < k).float().mean().item() * 100, 1) for k in (1, 5, 10)}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/siglip2-base-patch16-256")
    p.add_argument("--train", nargs="+", default=["train_data/siglip/hm_vi.jsonl", "train_data/siglip/vn.jsonl"])
    p.add_argument("--val", nargs="+", default=["train_data/siglip/vn_val.jsonl", "train_data/siglip/hm_val.jsonl"])
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lang", choices=["all", "en"], default="all")
    a = p.parse_args()
    torch.manual_seed(0); random.seed(0)
    os.makedirs(a.out, exist_ok=True)

    model = AutoModel.from_pretrained(a.model, torch_dtype=torch.float16).cuda().eval()
    proc = AutoProcessor.from_pretrained(a.model)
    tok = lambda texts: proc(text=[t.lower() for t in texts], padding="max_length", max_length=64,
                             truncation=True, return_tensors="pt")["input_ids"].cuda()

    train = [json.loads(l) for f in a.train for l in open(f)]
    vals = {os.path.basename(f): [json.loads(l) for l in open(f)] for f in a.val}
    cache_file = f"train_data/siglip/img_cache_{a.model.split('/')[-1]}.pt"
    cache = image_cache(model, proc, [r["image"] for r in train] + [r["image"] for v in vals.values() for r in v], cache_file)
    print(f"train {len(train)} dòng", {k: len(v) for k, v in vals.items()}, flush=True)

    # LoRA chỉ vào bộ mã hoá chữ (tên module có "text_model"); ảnh, embedding từ vựng giữ nguyên
    model.vision_model.cpu()  # ảnh đã cache, không cần trên GPU
    model.text_model.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # batch 256 vừa 8 GB
    lora = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.1,
                      target_modules=r".*text_model.*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)")
    model = get_peft_model(model, lora)
    base = model.base_model.model  # logit_scale/bias giữ nguyên (không đổi thứ hạng tìm kiếm)
    params = [x for x in model.parameters() if x.requires_grad]
    print("tham số train:", sum(x.numel() for x in params), flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    steps = a.epochs * (len(train) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)

    log = []
    model.eval()
    res = {k: evaluate(model, tok, v, cache) for k, v in vals.items()}
    print("epoch 0", res, flush=True); log.append(dict(epoch=0, **res))
    key = os.path.basename(a.val[0])
    best = res[key]["q_short"]["R@10"]
    for ep in range(1, a.epochs + 1):
        model.train()
        random.shuffle(train)
        for i in range(0, len(train) - a.batch + 1, a.batch):
            b = train[i:i + a.batch]
            g = [r["group"] for r in b]
            img = torch.stack([cache[r["image"]] for r in b]).cuda().float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t = embed(model.get_text_features(input_ids=tok([random.choice(texts_of(r, a.lang)) for r in b])))
            logits = t @ img.T * base.logit_scale.exp() + base.logit_bias
            labels = torch.tensor([[1.0 if x == y else -1.0 for y in g] for x in g], device="cuda")
            loss = -F.logsigmoid(labels * logits).sum() / len(b)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval()
        res = {k: evaluate(model, tok, v, cache) for k, v in vals.items()}
        print(f"epoch {ep} loss {loss.item():.3f}", res, flush=True); log.append(dict(epoch=ep, loss=loss.item(), **res))
        if res[key]["q_short"]["R@10"] > best:
            best = res[key]["q_short"]["R@10"]
            model.save_pretrained(f"{a.out}/lora"); json.dump(dict(epoch=ep, **res), open(f"{a.out}/best.json", "w"), indent=2)
    json.dump(log, open(f"{a.out}/log.json", "w"), indent=2)

    if os.path.exists(f"{a.out}/lora"):
        from peft import PeftModel
        m = AutoModel.from_pretrained(a.model, torch_dtype=torch.float32)
        m = PeftModel.from_pretrained(m, f"{a.out}/lora").merge_and_unload()
        m.save_pretrained(f"{a.out}/merged"); proc.save_pretrained(f"{a.out}/merged")
        print("lưu", f"{a.out}/merged", "best", best)


if __name__ == "__main__":
    main()
