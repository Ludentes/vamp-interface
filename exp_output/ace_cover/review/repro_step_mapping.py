"""Repro / checks for step indexing.

1. Driver's noise_start_step (run_cover.py) vs cover_core.noise_start_step on the sigmas ComfyUI actually
   builds (ModelSamplingAuraFlow shift 3 -> ModelSamplingDiscreteFlow, simple scheduler, 8 steps), re-implemented
   from comfy/model_sampling.py:289-312 and comfy/samplers.py:645-652.
2. KSamplerAdvanced(start_at_step=k): sample_sigmas = sigmas[k:] (comfy/samplers.py:1453-1455,1229); cover
   steps then = int((8-k)*s), same as upstream's recount on the truncated schedule.
3. Heun (comfy/k_diffusion/sampling.py:285,296) evaluates the corrector at sigmas[i+1]; nearest-sigma mapping
   assigns that eval to step i+1, so the last cover step's corrector runs NON-cover. Upstream switches only
   between steps (turbo.py:2091). Euler (what the driver uses) is unaffected.
Run: uv run --no-project --with torch python exp_output/ace_cover/review/repro_step_mapping.py
"""
import importlib.util
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("cc", REPO / "comfyui/custom_nodes/ace_cover_control/cover_core.py")
cc = importlib.util.module_from_spec(spec); sys.modules["cc"] = cc; spec.loader.exec_module(cc)

SHIFT, STEPS = 3.0, 8


def comfy_simple_sigmas(shift=SHIFT, steps=STEPS):
    t = torch.arange(1, 1001, 1) / 1000 * 1.0
    sig = shift * t / (1 + (shift - 1) * t)
    ss = len(sig) / steps
    return torch.FloatTensor([float(sig[-(1 + int(x * ss))]) for x in range(steps)] + [0.0])


def driver_noise_start_step(c):  # copied from exp_output/ace_cover/scripts/run_cover.py:68-73
    if c <= 0:
        return 0
    sig = [SHIFT * t / (1 + (SHIFT - 1) * t) for t in [1 - i / STEPS for i in range(STEPS)]]
    return min(range(STEPS), key=lambda i: abs(sig[i] - (1 - c)))


sig = comfy_simple_sigmas()
print("comfy sigmas:", [round(float(s), 4) for s in sig])
bad = [c for c in [i / 200 for i in range(200)] if driver_noise_start_step(c) != cc.noise_start_step(sig, c)]
print("1. driver vs core noise_start_step mismatches on c grid:", bad)

for k in range(STEPS):
    sub = sig[k:]
    flags = [cc.cover_active(float(sub[i]), sub, 0.5) for i in range(len(sub) - 1)]
    assert flags.count(True) == int((STEPS - k) * 0.5)
print("2. truncated-schedule cover counts match int((N-k)*s): OK")

s = 0.5
ncov = cc.cover_steps(STEPS, s)
heun_flags = []
for i in range(STEPS - 1):  # last step is Euler in k-diffusion heun when sigma_next == 0
    heun_flags.append((i, cc.cover_active(float(sig[i]), sig, s), cc.cover_active(float(sig[i + 1]), sig, s)))
mixed = [i for i, a, b in heun_flags if a != b]
print(f"3. heun, strength {s}: steps whose predictor/corrector see different conditions: {mixed}")
assert mixed == [ncov - 1]
print("REPRODUCED: with heun the corrector of step", ncov - 1, "uses the non-cover condition")

# 4. Tie at c=0.6 (1-c=0.4 is equidistant from 0.5 and 0.3): upstream (python floats, SHIFT_TIMESTEPS[3.0],
#    turbo.py:1929, min() keeps the first) picks index 6; cover_core on ComfyUI's float32 sigmas picks 7
#    (0.3 in float32 is 0.30000001). The driver's float64 formula agrees with upstream.
UP = [1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75, 0.6428571428571429, 0.5, 0.3]
up_idx = UP.index(min(UP, key=lambda x: abs(x - (1 - 0.6))))
print("4. c=0.6 tie: upstream", up_idx, "driver", driver_noise_start_step(0.6), "core", cc.noise_start_step(sig, 0.6))
