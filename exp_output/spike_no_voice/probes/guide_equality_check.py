"""Spike guides: (1) recon guide == A0 guide audio; (2) every guide's accompaniment part (guide - its stored lead part)
equals A0's (A0 guide - recon lead part); (3) lead RMS on sung frames vs A0's vocal.
Usage: python guide_equality_check.py NAME [NAME ...]   (NAMEs under exp_output/spike_no_voice/guides)"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
ARCH = Path(__file__).resolve().parents[1]
REPO = ARCH.parents[1]
rd = lambda p: sf.read(p, always_2d=True)[0].mean(1)
a0 = rd(REPO / "exp_output/guide_pitch_ru/guides/v3b_ru_c1f_pexp60fixvib_full_guide.flac")
rl = rd(ARCH / "guides/v3b_ru_c1f_recon_lead.flac")
acc0 = a0 - rl
print(f"recon: max|recon_guide - A0| = {np.abs(rd(ARCH/'guides/v3b_ru_c1f_recon_guide.flac') - a0).max():.2e}")
for name in sys.argv[1:]:
    g, l = rd(ARCH / f"guides/{name}_guide.flac"), rd(ARCH / f"guides/{name}_lead.flac")
    m = json.loads((ARCH / f"guides/{name}.json").read_text())
    acc = g - l
    print(f"{name}: len {len(g)}, max|acc - acc_A0| = {np.abs(acc - acc0).max():.2e}, "
          f"lead rms {np.sqrt(np.mean(l**2)):.4f} (A0 vocal {np.sqrt(np.mean(rl**2)):.4f}), peak {m.get('peak', float('nan')):.3f}")
