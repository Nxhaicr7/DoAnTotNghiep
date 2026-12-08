"""Đo VRAM thật của tryon-service và search-service trên laptop (nguồn cho Bảng 3.1 / 4.3 và README service).

Cách đo: nvidia-smi --query-compute-apps lấy bộ nhớ GPU của từng tiến trình (đã gồm CUDA context, đúng con số
"có vừa card 8 GB không"), đọc mỗi 0,2 s. Mỗi cấu hình: bật service → chờ /health → đo lúc nghỉ 3 s → gửi yêu cầu
→ ghi đỉnh → tắt service. Cần GPU trống, cổng 8001/8002 trống.

Cấu hình:
  tryon        thử đồ một mình: 3 lần áo (SHIRT) + 3 lần quần dài (PANTS, có mask theo dáng)
  search       tìm kiếm một mình, SEARCH_VISION=cuda: 20 lần chữ + 20 lần ảnh
  search_cpu   như trên nhưng phần mã hoá ảnh chạy CPU (chạy bản sao app.py với .env riêng trong thư mục tạm)
  both         thử đồ + tìm kiếm cùng lúc, gửi yêu cầu song song

  ~/miniconda3/envs/idvision/bin/python scripts/bench/measure_vram.py  → results/vram/vram_<ngày>.json + .log
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
AI = os.path.join(ROOT, "ai-services")
SAMPLES = os.path.join(AI, "tryon-service/samples")
PY_TRYON = os.path.expanduser("~/vton_bench/.venv_cat/bin/python")
PY_SEARCH = os.path.expanduser("~/miniconda3/envs/idvision/bin/python")


def gpu_apps():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return {int(p): int(m) for p, m in (l.split(", ") for l in out.strip().splitlines() if l.strip())}


def gpu_total_used():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,name,driver_version",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    used, total, name, drv = out.split(", ")
    return int(used), int(total), name, drv


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.peak_total, self.stop_flag, self.samples = {}, 0, False, []

    def run(self):
        while not self.stop_flag:
            apps = gpu_apps()
            used = gpu_total_used()[0]
            self.samples.append((time.time(), apps, used))
            for p, m in apps.items():
                self.peak[p] = max(self.peak.get(p, 0), m)
            self.peak_total = max(self.peak_total, used)
            time.sleep(0.2)


def start(name, py, cwd, port):
    log = open(os.path.join(OUT_DIR, f"{name}_{port}.server.log"), "w")
    proc = subprocess.Popen([py, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(port)],
                            cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 900:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} thoát sớm, xem {log.name}")
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).ok:
                return proc, round(time.time() - t0, 1)
        except requests.RequestException:
            pass
        time.sleep(2)
    raise RuntimeError(f"{name} không lên sau 900 s")


def stop(proc):
    proc.terminate()
    try:
        proc.wait(30)
    except subprocess.TimeoutExpired:
        proc.kill()


def tryon_load(n_each=3):
    secs = []
    for ptype in ("SHIRT", "PANTS"):
        for _ in range(n_each):
            with open(f"{SAMPLES}/person.jpg", "rb") as p, open(f"{SAMPLES}/cloth.jpg", "rb") as c:
                r = requests.post("http://127.0.0.1:8001/tryon", files={"person": p, "cloth": c},
                                  data={"product_type": ptype}, timeout=120)
            r.raise_for_status()
            secs.append((ptype, float(r.headers.get("X-Tryon-Seconds", "nan"))))
    return secs


def search_load(n=20):
    queries = ["áo sơ mi trắng nam", "quần jean xanh nữ", "chân váy xếp ly", "áo len cổ lọ màu kem", "ao thun den"]
    for i in range(n):
        requests.post("http://127.0.0.1:8002/search/text", json={"query": queries[i % len(queries)], "k": 20},
                      timeout=30).raise_for_status()
    for i in range(n):
        img = f"{SAMPLES}/{'cloth' if i % 2 else 'person'}.jpg"
        with open(img, "rb") as f:
            requests.post("http://127.0.0.1:8002/search/image", files={"image": f}, data={"k": "20"},
                          timeout=30).raise_for_status()
    return 2 * n


def run(name, services, load):
    print(f"== {name}", flush=True)
    procs, boot = {}, {}
    try:
        for sname, py, cwd, port in services:
            procs[sname], boot[sname] = start(sname, py, cwd, port)
        time.sleep(3)
        idle = gpu_apps()
        s = Sampler()
        s.start()
        info = load()
        time.sleep(1)
        s.stop_flag = True
        s.join()
        res = {"boot_s": boot, "load": info, "peak_total_mib": s.peak_total, "services": {}}
        for sname, proc in procs.items():
            res["services"][sname] = {"pid": proc.pid, "idle_mib": idle.get(proc.pid), "peak_mib": s.peak.get(proc.pid)}
        print(json.dumps(res, ensure_ascii=False), flush=True)
        return res
    finally:
        for proc in procs.values():
            stop(proc)
        time.sleep(5)


if __name__ == "__main__":
    day = time.strftime("%Y-%m-%d")
    OUT_DIR = os.path.join(ROOT, "results/vram", day)
    os.makedirs(OUT_DIR, exist_ok=True)
    others = gpu_apps()  # tiến trình nhỏ của desktop (kwin ~7 MiB) chấp nhận được, ghi lại vào kết quả
    if any(m > 100 for m in others.values()):
        sys.exit(f"GPU đang có tiến trình khác: {others} — tắt trước khi đo")
    used, total, gpu, drv = gpu_total_used()

    # bản sao search-service với .env riêng: SEARCH_VISION=cpu (app.py ưu tiên .env cạnh nó hơn biến môi trường)
    cpu_dir = tempfile.mkdtemp(prefix="search_cpu_")
    shutil.copy(os.path.join(AI, "search-service/app.py"), cpu_dir)
    env_lines = open(os.path.join(AI, "search-service/.env")).read().splitlines()
    with open(os.path.join(cpu_dir, ".env"), "w") as f:
        f.write("\n".join(l for l in env_lines if not l.startswith("SEARCH_VISION=")) + "\nSEARCH_VISION=cpu\n")

    T = ("tryon", PY_TRYON, os.path.join(AI, "tryon-service"), 8001)
    S = ("search", PY_SEARCH, os.path.join(AI, "search-service"), 8002)
    S_CPU = ("search", PY_SEARCH, cpu_dir, 8002)

    def both():
        with ThreadPoolExecutor(2) as ex:
            a, b = ex.submit(tryon_load), ex.submit(search_load)
            return {"tryon": a.result(), "search_requests": b.result()}

    results = {"gpu": gpu, "driver": drv, "total_mib": total, "idle_used_before_mib": used, "other_gpu_apps_mib": others,
               "method": "nvidia-smi --query-compute-apps (MiB/tiến trình, gồm CUDA context), lấy mẫu 0,2 s",
               "runs": {}}
    results["runs"]["tryon"] = run("tryon", [T], tryon_load)
    results["runs"]["search"] = run("search", [S], search_load)
    results["runs"]["search_cpu"] = run("search_cpu", [S_CPU], search_load)
    results["runs"]["both"] = run("both", [T, S], both)
    shutil.rmtree(cpu_dir, ignore_errors=True)
    out = os.path.join(OUT_DIR, "vram.json")
    json.dump(results, open(out, "w"), ensure_ascii=False, indent=2)
    print("→", out)
