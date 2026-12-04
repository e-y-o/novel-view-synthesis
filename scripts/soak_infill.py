"""Infill memory soak with the real models over HTTP (M4/T13).

    uv run python scripts/soak_infill.py [--generations 20] [--uploads 6] [--cancels 3]

Starts ``nvs serve`` (temporary data dir, infill idle exit after 12 s), uploads 3 generated photos, then runs a mixed
workload: generations with alternating poses and crop sizes, extra uploads, coverage bursts, forced cancels. Records
device memory at idle before and after, the number of GPU worker processes, leftovers in ``work/``, and the time to
analyse a fresh 12 MP photo before and after. Prints a summary and writes ``data/bench/soak-infill.json``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from nvs.core.camera import orbit_pose

ROOT = Path(__file__).resolve().parents[1]
PORT = 8797
BASE = f"http://127.0.0.1:{PORT}"


def photo(w: int, h: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([x / w * 200 + 30, y / h * 180 + 40, (x + y) / (w + h) * 220], -1)
    for _ in range(10):
        x0, y0 = int(rng.integers(0, w - 300)), int(rng.integers(0, h - 300))
        img[y0 : y0 + int(rng.integers(80, 300)), x0 : x0 + int(rng.integers(80, 300))] = rng.integers(
            20, 235, 3
        )
    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def used_gib() -> float:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout
    return float(out.split()[0]) / 1024


def gpu_workers(server_pid: int) -> int:
    """Python processes spawned (directly or indirectly) by the server."""
    ps = (
        "$all = Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Select-Object ProcessId,ParentProcessId,CommandLine;"
        "$all | ConvertTo-Json -Compress"
    )
    raw = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout
    procs = json.loads(raw or "[]")
    procs = [procs] if isinstance(procs, dict) else procs
    kids: dict[int, list[dict]] = {}
    for p in procs:
        kids.setdefault(p["ParentProcessId"], []).append(p)
    todo, found = [server_pid], []
    while todo:
        for c in kids.get(todo.pop(), []):
            found.append(c)
            todo.append(c["ProcessId"])
    return sum(1 for p in found if "spawn_main" in (p.get("CommandLine") or ""))


def upload(c: httpx.Client, data: bytes, name: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    sid = c.post("/api/sessions", files={"file": (name, data)}).json()["id"]
    while True:
        s = c.get(f"/api/sessions/{sid}").json()
        if s["state"] in ("ready", "error"):
            assert s["state"] == "ready", s
            return sid, time.perf_counter() - t0
        time.sleep(0.05)


def pose(yaw: float, pitch: float) -> dict:
    R, t = orbit_pose(yaw, pitch, 3.0, 0.0, (0.0, 0.0))
    return {"R": R.tolist(), "t": t.tolist()}


def wait_job(c: httpx.Client, job: str, timeout: float = 300) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        body = c.get(f"/api/jobs/{job}").json()
        if body["state"] in ("done", "cancelled", "error"):
            return body
        time.sleep(0.2)
    raise TimeoutError(job)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--uploads", type=int, default=6)
    ap.add_argument("--cancels", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    data = Path(tempfile.mkdtemp(prefix="nvs-soak-"))
    env = {**os.environ, "NVS_ACCEPT_DEPTHPRO2_LICENSE": "1", "NVS_ACCEPT_INFILL_LICENSE": "1"}
    cmd = [sys.executable, "-m", "nvs.cli.main", "serve", "--port", str(PORT), "--data-dir", str(data),
           "--accept-license", "--infill-idle-minutes", "0.2"]  # fmt: skip
    server = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    res: dict = {"errors": []}
    try:
        with httpx.Client(base_url=BASE, timeout=300) as c:
            for _ in range(600):
                try:
                    if c.get("/api/status").json()["worker"]["state"] == "ready":
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)
            time.sleep(2)
            res["idle_before_gib"] = round(used_gib(), 2)
            _, res["analyze_12mp_before_s"] = upload(c, photo(4000, 3000, 900), "before.jpg")
            sids = [upload(c, photo(2048, 1536, s), f"s{s}.jpg")[0] for s in range(3)]
            done, cancelled, t_gen, extra, peak = 0, 0, [], 0, 0.0
            cancel_at = set(rnd.sample(range(a.generations), a.cancels))
            for i in range(a.generations):
                sid = sids[i % 3]
                if i % max(1, a.generations // a.uploads) == 0 and extra < a.uploads:
                    upload(c, photo(1600, 1200, 100 + i), f"x{i}.jpg")
                    extra += 1
                if i % 4 == 0:  # coverage burst
                    for k in range(10):
                        c.post(f"/api/sessions/{sid}/coverage", json=pose(2 + k * 0.5, 1))
                yaw = rnd.choice([-8, -5, -3, 3, 5, 8])
                body = {
                    **pose(yaw, rnd.choice([-3, 0, 3])),
                    "options": {"seed": i, "crop_max": [1024, 1280, 1536][i % 3]},
                }
                t0 = time.perf_counter()
                r = c.post(f"/api/sessions/{sid}/infill", json=body)
                if r.status_code != 202:
                    res["errors"].append(f"{i}: POST {r.status_code} {r.text[:150]}")
                    continue
                job = r.json()["job_id"]
                if i in cancel_at:
                    time.sleep(rnd.uniform(1.0, 4.0))
                    c.delete(f"/api/jobs/{job}")
                    state = wait_job(c, job)["state"]
                    cancelled += state == "cancelled"
                else:
                    b = wait_job(c, job)
                    if b["state"] == "done":
                        done += 1
                        t_gen.append(time.perf_counter() - t0)
                    else:
                        res["errors"].append(f"{i}: {b['state']} {b['error']}")
                peak = max(peak, used_gib())
                print(
                    f"{i + 1}/{a.generations} done={done} cancelled={cancelled} used={used_gib():.2f}",
                    flush=True,
                )
            res.update(done=done, cancelled=cancelled, uploads=extra + 4, peak_sampled_gib=round(peak, 2))
            res["gen_median_s"] = round(float(np.median(t_gen)), 2) if t_gen else None
            res["workers_after_generations"] = gpu_workers(server.pid)
            time.sleep(25)  # the infill worker idles out
            res["workers_after_idle"] = gpu_workers(server.pid)
            res["idle_after_gib"] = round(used_gib(), 2)
            status = c.get("/api/status").json()
            res["status_infill"] = status.get("infill")
            res["queue_after"] = status["queue"]
            leftovers = [str(p) for p in data.glob("sessions/*/work/*")]
            res["work_leftovers"] = len(leftovers)
            _, res["analyze_12mp_after_s"] = upload(c, photo(4000, 3000, 901), "after.jpg")
            r = c.post(f"/api/sessions/{sids[0]}/infill", json={**pose(6, 0), "options": {"seed": 999}})
            res["generation_after_idle"] = wait_job(c, r.json()["job_id"])["state"]
    finally:
        server.terminate()
        try:
            server.wait(20)
        except subprocess.TimeoutExpired:
            server.kill()
    out = ROOT / "data" / "bench" / "soak-infill.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
