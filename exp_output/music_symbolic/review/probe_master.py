# probe 3: master_to_target on a synthetic dynamic mix: how much the "limiter" actually reduces peaks
import sys; sys.path.insert(0, "/home/newub/w/vamp-interface")
import numpy as np
from scripts.music_symbolic.stages_audio import master_to_target, lufs, true_peak_db, SR
rng = np.random.default_rng(0)
n = SR * 20
t = np.arange(n) / SR
x = np.zeros(n)
for k in range(10):                       # struck tones: fast attack, exponential decay
    s = int(k * 2 * SR)
    f = 220 * 2 ** (rng.integers(0, 24) / 12)
    m = np.arange(n - s) / SR
    x[s:] += 0.3 * np.sin(2 * np.pi * f * m) * np.exp(-m * 12)
x += 0.02 * np.sin(2 * np.pi * 330 * t)    # sustained bed
mix = np.stack([x, x]).astype(np.float32)
out, log = master_to_target(mix)
lin = mix * 10 ** ((-14 - lufs(mix.T)) / 20)
print(log)
print("true peak with gain only:", round(true_peak_db(lin.T), 2))
print("peak reduction actually applied vs gain-only (dB):", round(true_peak_db(lin.T) - true_peak_db(out.T), 2))
