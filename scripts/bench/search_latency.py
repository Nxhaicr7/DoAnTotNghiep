"""Đo P50/P95/P99 độ trễ service tìm kiếm dưới tải (đề cương 5.2), khi thử đồ TẮT và khi thử đồ ĐANG CHẠY liên tục.

Đo phía client (cả HTTP), bỏ 20 yêu cầu khởi động. Mỗi ô: N yêu cầu (mặc định 1000) ở mức đồng thời 1 và 4:
  text_k20     POST /search/text k=20  (web gõ tìm kiếm)
  text_k10000  POST /search/text k=10000 (đường chatbot: xếp hạng cả catalog, ~6k kết quả JSON)
  image_k20    POST /search/image k=20 (ảnh sản phẩm trải phẳng khác nhau)
--tryon on: một luồng nền luôn giữ đúng 1 yêu cầu /tryon đang chạy (ảnh mẫu ai-services/tryon-service/samples). Ghi kèm nhiệt độ GPU, xung SM,
VRAM mỗi giây và danh sách tiến trình GPU (tiến trình khác, vd game, làm số liệu kém sạch).
  python scripts/bench/search_latency.py --tryon off     (cần 8002)
  python scripts/bench/search_latency.py --tryon on      (cần 8001 + 8002)
→ results/search_latency/latency_tryon_{off,on}.json
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
SAMPLES = os.path.join(ROOT, "ai-services/tryon-service/samples")


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def gpu_sample():
    q = "temperature.gpu,clocks.sm,memory.used,utilization.gpu"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [float(x) for x in out.strip().split(", ")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tryon", choices=["off", "on"], required=True)
    ap.add_argument("--search", default=os.environ.get("SEARCH_URL", "http://localhost:8002"))
    ap.add_argument("--tryon-url", default=os.environ.get("TRYON_URL", "http://localhost:8001"))
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()

    queries = [json.loads(l)["query"] for l in open(os.path.join(ROOT, "results/siglip_vn/manual_eval/queries.jsonl"))]
    cat = [json.loads(l) for l in open(os.path.join(ROOT, "train_data/products.jsonl"))]
    imgs = [open(os.path.join(ROOT, p["images"]["product"][0]), "rb").read() for p in random.Random(0).sample(cat, 50)]
    local = threading.local()

    def sess():
        if not hasattr(local, "s"):
            local.s = requests.Session()
        return local.s

    def call(kind, i):
        t = time.perf_counter()
        if kind == "image_k20":
            r = sess().post(f"{a.search}/search/image", files={"image": ("x.jpg", imgs[i % len(imgs)])}, data={"k": 20}, timeout=60)
        else:
            r = sess().post(f"{a.search}/search/text", json={"query": queries[i % len(queries)],
                                                             "k": 20 if kind == "text_k20" else 10000}, timeout=60)
        ms = (time.perf_counter() - t) * 1000
        return ms if r.status_code == 200 else None

    stop, tryon_done, tryon_secs, gpu = threading.Event(), [0], [], []

    def tryon_loop():
        s = requests.Session()
        while not stop.is_set():
            r = s.post(f"{a.tryon_url}/tryon", data={"product_type": "SHIRT"}, timeout=120, files={
                "person": open(os.path.join(SAMPLES, "person.jpg"), "rb"), "cloth": open(os.path.join(SAMPLES, "cloth.jpg"), "rb")})
            if r.status_code == 200:
                tryon_done[0] += 1
                tryon_secs.append(float(r.headers["X-Tryon-Seconds"]))

    def gpu_loop():
        while not stop.is_set():
            gpu.append(gpu_sample())
            time.sleep(1)

    threading.Thread(target=gpu_loop, daemon=True).start()
    if a.tryon == "on":
        threading.Thread(target=tryon_loop, daemon=True).start()
        time.sleep(8)  # để thử đồ vào trạng thái chạy đều
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    res = dict(tryon=a.tryon, n_per_cell=a.n, gpu_processes=apps, cells={})
    for kind in ("text_k20", "text_k10000", "image_k20"):
        for conc in (1, 4):
            with ThreadPoolExecutor(conc) as ex:
                list(ex.map(lambda i: call(kind, i), range(20)))  # khởi động, bỏ
                t0 = time.perf_counter()
                ms = list(ex.map(lambda i: call(kind, i), range(a.n)))
                wall = time.perf_counter() - t0
            ok = [x for x in ms if x is not None]
            cell = dict(n=len(ok), errors=len(ms) - len(ok), p50=round(pct(ok, 50), 1), p95=round(pct(ok, 95), 1),
                        p99=round(pct(ok, 99), 1), mean=round(statistics.mean(ok), 1), rps=round(len(ok) / wall, 1))
            res["cells"][f"{kind}_c{conc}"] = cell
            print(kind, f"c{conc}", cell, flush=True)
    stop.set()
    if gpu:
        res["gpu"] = {k: dict(min=min(x[i] for x in gpu), max=max(x[i] for x in gpu), mean=round(statistics.mean(x[i] for x in gpu), 1))
                      for i, k in enumerate(["temp_c", "sm_mhz", "mem_mib", "util_pct"])}
    if a.tryon == "on":
        res["tryon_completed"] = tryon_done[0]
        res["tryon_seconds_p50"] = round(pct(tryon_secs, 50), 2) if tryon_secs else None
    os.makedirs(os.path.join(ROOT, "results/search_latency"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, f"results/search_latency/latency_tryon_{a.tryon}.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "cells"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
