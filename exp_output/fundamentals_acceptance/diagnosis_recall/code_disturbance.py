"""How much does the band change what ACE receives? For each song, compare the band guide with the same guide's
voice alone, on sung 200 ms windows (voice RMS > 10 % of max), at each stage of ACE's input path:
VAE latent (cosine), 5 Hz code digits (pitch digits 0+2, texture digits 1,3,4,5; exact code), detokenized hints
(cosine; what the DiT's source channel sees). Reads exp_output/ace_direct/audio/{clips,codes}/fa_<song>_{band,voice}."""
import sys
from pathlib import Path
import numpy as np
A = Path(__file__).resolve().parents[3] / "exp_output/ace_direct/audio"
def cos(a, b): return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
def rowcos(a, b): return np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
print(f"{'song':8s} {'sung':>4s} {'lat cos':>7s} {'hint cos':>8s} {'pitch dig':>9s} {'texture dig':>11s} {'exact':>6s} {'voice pitch=band? baseline':>10s}")
for song in sys.argv[1:] or ["jazz", "blues", "modal", "electro"]:
    b, v = (np.load(A / f"codes/fa_{song}_{k}.npz") for k in ("band", "voice"))
    y = np.load(A / f"clips/fa_{song}_voice.npy")[0]; W = 48000 // 5
    n = min(len(b["q6_mean"]), len(v["q6_mean"]), len(y) // W)
    e = np.array([np.sqrt(np.mean(y[i*W:(i+1)*W] ** 2)) for i in range(n)]); sung = e > 0.1 * e.max()
    qb, qv = b["q6_mean"][:n][sung], v["q6_mean"][:n][sung]
    pitch = np.mean(np.all(qb[:, [0, 2]] == qv[:, [0, 2]], 1)); tex = np.mean(qb[:, [1, 3, 4, 5]] == qv[:, [1, 3, 4, 5]])
    exact = np.mean(b["idx_mean"][:n][sung] == v["idx_mean"][:n][sung])
    fr = np.repeat(sung, 5); T = min(len(fr), len(b["lat_mean"]), len(v["lat_mean"]))
    lc = np.median(rowcos(b["lat_mean"][:T][fr[:T]], v["lat_mean"][:T][fr[:T]]))
    hc = np.median(rowcos(b["hints_mean"][:T][fr[:T]], v["hints_mean"][:T][fr[:T]]))
    sh = np.roll(qv, 7, 0); base = np.mean(np.all(qb[:, [0, 2]] == sh[:, [0, 2]], 1))   # timing-destroyed baseline
    print(f"{song:8s} {sung.sum():4d} {lc:7.2f} {hc:8.2f} {pitch:9.2f} {tex:11.2f} {exact:6.2f} {base:10.2f}")
