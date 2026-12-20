"""Control (d) of the slow-start follow-up: post-mix levelling only, no regeneration.

Gentle upward compression of quiet sections: the 3 s-smoothed RMS envelope (dB) is compared with the song's
75th-percentile 1 s level; sections below it get half the shortfall back, capped at +6 dB, with the gain curve
smoothed over 2 s. Loud sections are untouched. If the result's peak exceeds the original's, the whole file is
scaled down to the original peak (no limiter).

Writes audio/songs/umka_<lang>_v2_d72lev_s<seed>_00001.flac and copies the AAS JSON and lyric text under the
new tag so the normal scoring runs on it (the AAS numbers are the source render's: levelling does not change
what ACE generated).

Run: exp_output/ace_pauses/scripts/uvrun.sh python -I exp_output/ace_pauses/scripts/level.py [src_variant=_v2_d72]
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "exp_output/ace_pauses"
SRC = sys.argv[1] if len(sys.argv) > 1 else "_v2_d72"
DST = SRC + "lev"


def level(y, sr, ratio=0.5, max_gain_db=6.0):
    mono = y.mean(1)
    p = uniform_filter1d(mono ** 2, size=int(3.0 * sr), mode="nearest")
    env = 10 * np.log10(p + 1e-12)
    n = sr
    k = len(mono) // n
    target = np.percentile(10 * np.log10(np.mean(mono[: k * n].reshape(k, n) ** 2, axis=1) + 1e-12), 75)
    g = np.clip(ratio * (target - env), 0.0, max_gain_db)
    g = uniform_filter1d(g, size=int(2.0 * sr), mode="nearest")
    out = y * (10 ** (g / 20))[:, None]
    pk0, pk1 = np.abs(y).max(), np.abs(out).max()
    if pk1 > pk0:
        out *= pk0 / pk1
    return out.astype(np.float32)


def main():
    for f in sorted((A / "audio/songs").glob(f"umka_*{SRC}_s*_00001.flac")):
        lang = f.name.split("_")[1]
        seed = f.name.split("_s")[-1].split("_")[0]
        if not f.name.startswith(f"umka_{lang}{SRC}_s"):
            continue
        dst = A / "audio/songs" / f"umka_{lang}{DST}_s{seed}_00001.flac"
        if dst.exists():
            continue
        y, sr = sf.read(f, always_2d=True)
        sf.write(dst, level(y, sr), sr)
        shutil.copy(A / "aas" / f"umka_{lang}{SRC}_s{seed}.json", A / "aas" / f"umka_{lang}{DST}_s{seed}.json")
        shutil.copy(A / "scripts/workflows" / f"lyrics_umka_{lang}{SRC}.txt",
                    A / "scripts/workflows" / f"lyrics_umka_{lang}{DST}.txt")
        print(dst.name)


if __name__ == "__main__":
    main()
