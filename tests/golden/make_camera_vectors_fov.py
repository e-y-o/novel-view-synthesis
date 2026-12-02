"""Generate tests/golden/camera_vectors_fov.json (run manually: ``uv run python tests/golden/make_camera_vectors_fov.py``).

Same convention and independent pure-Python float64 maths as ``make_camera_vectors.py``, with a virtual field of
view: source pixels are unprojected with ``f_src`` and projected with ``f_target = f_src * f_scale`` (M3 T08).
``camera_vectors.json`` (36 cases, ``f_scale`` = 1) is untouched. Both the Python tests and the TypeScript tests
load this file.
"""

import json
import math
import random
from pathlib import Path

from nvs.core.camera import orbit_pose

SEED = 20261127
N_CASES, N_PIXELS = 30, 8
F_SCALES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0]


def expected(case, rng):
    W, H, f_src, f_tgt = case["width"], case["height"], case["f_src"], case["f_target"]
    R, t = case["R"], case["t"]
    cx, cy = (W - 1) / 2, (H - 1) / 2
    pixels = []
    while len(pixels) < N_PIXELS:
        u, v, z = rng.uniform(0, W - 1), rng.uniform(0, H - 1), rng.uniform(0.5, 30.0)
        P = [(u - cx) / f_src * z, (v - cy) / f_src * z, z]
        d = [P[i] - t[i] for i in range(3)]
        Q = [sum(R[r][c] * d[r] for r in range(3)) for c in range(3)]  # R^T d
        if Q[2] < 0.1:
            continue
        pixels.append(
            {
                "u": u,
                "v": v,
                "z": z,
                "u_t": f_tgt * Q[0] / Q[2] + cx,
                "v_t": f_tgt * Q[1] / Q[2] + cy,
                "z_t": Q[2],
            }
        )
    return pixels


def main():
    rng = random.Random(SEED)
    cases = []
    for i in range(N_CASES):
        W, H = rng.choice([(640, 480), (1000, 750), (480, 640), (1920, 1080), (301, 203)])
        f_src = rng.uniform(0.6, 2.0) * max(W, H)
        f_scale = F_SCALES[i % len(F_SCALES)]
        case = {
            "id": i,
            "width": W,
            "height": H,
            "f_src": f_src,
            "f_scale": f_scale,
            "f_target": f_src * f_scale,
        }
        orbit = {
            "yaw_deg": rng.uniform(-20, 20),
            "pitch_deg": rng.uniform(-15, 15),
            "pivot_z": rng.uniform(1.0, 8.0),
            "dolly": rng.uniform(-1.0, 2.0),
            "pan": [rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)],
        }
        R, t = orbit_pose(**{**orbit, "pan": tuple(orbit["pan"])})
        case["orbit"] = orbit
        case["R"] = R.double().tolist()
        case["t"] = t.double().tolist()
        case["pixels"] = expected(case, rng)
        # the identity pose maps pixel (u, v) to the magnified position about the principal point
        cx, cy = (W - 1) / 2, (H - 1) / 2
        u, v = rng.uniform(0, W - 1), rng.uniform(0, H - 1)
        case["identity"] = {
            "u": u,
            "v": v,
            "u_t": cx + (u - cx) * f_scale,
            "v_t": cy + (v - cy) * f_scale,
        }
        cases.append(case)
    out = Path(__file__).with_name("camera_vectors_fov.json")
    doc = {
        "seed": SEED,
        "convention": "OpenCV; P_target = R^T (P - t); unproject with f_src, project with f_target = f_src * f_scale",
        "cases": cases,
    }
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {len(cases)} cases to {out} (math.pi={math.pi:.3f})")


if __name__ == "__main__":
    main()
