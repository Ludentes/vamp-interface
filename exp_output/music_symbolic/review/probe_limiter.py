# probe 2: what pedalboard.Limiter(threshold_db=T) does to peaks and to material under T
import numpy as np, pedalboard as pb
sr = 44100 * 4
t = np.arange(sr * 2) / sr
for amp_db in (-20.0, -8.0, -3.0, 0.0):
    x = (10 ** (amp_db / 20) * np.sin(2 * np.pi * 220 * t)).astype(np.float32)[None, :].repeat(2, 0)
    y = pb.Pedalboard([pb.Limiter(threshold_db=-1.6, release_ms=80)])(x, sr)
    pk = lambda a: 20 * np.log10(np.max(np.abs(a[:, sr:])) + 1e-12)
    print(f"in peak {pk(x):6.2f} dB -> out peak {pk(y):6.2f} dB")
print("-- quieter inputs, and threshold -1.0 vs -2.5")
for thr in (-1.0, -2.5):
    for amp_db in (-40.0, -30.0, -12.0):
        x = (10 ** (amp_db / 20) * np.sin(2 * np.pi * 220 * t)).astype(np.float32)[None, :].repeat(2, 0)
        y = pb.Pedalboard([pb.Limiter(threshold_db=thr, release_ms=80)])(x, sr)
        pk = lambda a: 20 * np.log10(np.max(np.abs(a[:, sr:])) + 1e-12)
        print(f"thr {thr}: in {pk(x):6.2f} -> out {pk(y):6.2f} (gain {pk(y)-pk(x):+.2f})")
