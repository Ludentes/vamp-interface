"""Compare codes of ru_orig with its +-1, +-2 (ace_direct) and +-6, +-12 (this archive) pitch shifts on sung frames:
exact code, all-digit agreement, per-digit agreement, d0+d2 joint agreement; baseline = itself shifted 5 s.
The alias claim predicts +-12 (and +-6 on d0) near the 80 ms-delay level, far above +-1.
Run: .venv-music/bin/python -I shift_compare.py > results/shift_codes.md"""
import sys
from pathlib import Path
import numpy as np
A = Path(__file__).resolve().parents[1]
D = A.parents[0] / "ace_direct"
sys.path.insert(0, str(D / "scripts"))
import analyse_codes as AC  # noqa: E402
ld = lambda p: {k: v for k, v in np.load(p).items()}
ref = ld(D / "audio/codes/ru_orig.npz")
n = 200                                    # 40 s of codes, the shifted clips' length
sung = AC.frame_pitch(AC.MIDI["ru_s1"], len(ref["idx_mean"])) > 0
def row(label, other):
    m = sung[:n]
    a, b = ref["idx_mean"][:n][m], other["idx_mean"][:n][m]
    da, db = AC.digits(a), AC.digits(b)
    e = np.mean(da == db, 0)
    j02 = np.mean((da[:, 0] == db[:, 0]) & (da[:, 2] == db[:, 2]))
    print(f"| {label} | {np.mean(a == b):.3f} | {np.mean(da == db):.3f} | {e[0]:.2f} | {e[2]:.2f} | "
          f"{np.mean(e[[1,3,4,5]]):.2f} | {j02:.2f} |")
print("| pair (vs ru_orig, sung frames, first 40 s) | exact | all digits | d0 | d2 | d1,3,4,5 | d0+d2 joint |")
print("|---|---|---|---|---|---|---|")
for st in (-12, -6, -2, -1, 1, 2, 6, 12):
    p = (A / f"audio/codes/ru_orig_ps{st:+d}.npz") if abs(st) >= 6 else (D / f"audio/codes/ru_orig_ps{st:+d}.npz")
    if p.exists(): row(f"pitch-shift {st:+d}", ld(p))
row("+3 re-rendered (ru_t67)", ld(D / "audio/codes/ru_t67.npz"))
row("delayed 80 ms", ld(D / "audio/codes/ru_orig_tshift80ms.npz"))
row("itself shifted 5 s (baseline)", AC.shifted(ref))
print(f"\nsung frames: {int(sung[:n].sum())} of {n}")
