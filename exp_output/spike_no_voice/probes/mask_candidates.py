"""Falsifier for idea 4 (pitch-limited LM codes, adversarial review): if the LM's codes are masked to the score note's
d0+d2 value (table from ace_direct's clean chromatic scales), how many notes in MIDI 55-72 share that value?
Per 200 ms code frame of the RU main-song score (A0's breath-free score MIDI, guide timeline), sung frames only.
Reports median candidate-set size, share of frames whose set has >= 3 notes, and share containing a +-1 neighbour;
same for the full 6-digit modal code as a contrast. Tables per scale source (sine, saw, vowel).
Run: .venv-music/bin/python -I mask_candidates.py > results/mask_candidates.md"""
import collections, json, sys
from pathlib import Path
import numpy as np
A = Path(__file__).resolve().parents[1]
D = A.parents[0] / "ace_direct"
sys.path.insert(0, str(D / "scripts"))
import analyse_codes as AC  # noqa: E402
LEVELS = np.array([8, 8, 8, 5, 5, 5]); BASIS = np.cumprod([1, 8, 8, 8, 5, 5])
notes = json.loads((D / "results/scale_notes.json").read_text())
score = A.parents[0] / "guide_pitch_ru/guides/v3b_ru_c1f_pexp60fixvib_full_score_sung.mid"
n = int(170 * 5)
fp = AC.frame_pitch(score, n)
fp = fp[fp > 0]
LO, HI = 55, 72
print(f"# Candidate notes per code frame under a digit mask (RU main song, {len(fp)} sung 200 ms frames, "
      f"score MIDI {fp.min()}-{fp.max()}, candidate window {LO}-{HI})\n")
print("| scale source | digits | median set size | frames with >= 3 notes | frames with a +-1 neighbour | "
      "frames with the octave (+-12) |\n|---|---|---|---|---|---|")
for kind in ("sine", "saw", "vowel"):
    idx = np.load(D / f"audio/codes/scale_{kind}.npz")["idx_mean"]
    dig = (idx[:, None] // BASIS) % LEVELS
    tab = {}
    for i, nn in enumerate(notes):
        d = dig[5 * i:5 * i + 4]
        tab[nn["midi"]] = tuple(collections.Counter(d[:, j].tolist()).most_common(1)[0][0] for j in range(6))
    for name, cols in (("d0+d2", [0, 2]), ("all 6", list(range(6)))):
        key = {m: tuple(tab[m][c] for c in cols) for m in tab}
        sizes, nb, octv = [], [], []
        for p in fp:
            cand = [m for m in range(LO, HI + 1) if key[m] == key[p]]
            sizes.append(len(cand)); nb.append(any(abs(m - p) == 1 for m in cand))
            octv.append(any(abs(m - p) == 12 for m in cand))
        sizes = np.array(sizes)
        print(f"| {kind} | {name} | {np.median(sizes):.0f} | {np.mean(sizes >= 3):.2f} | {np.mean(nb):.2f} | "
              f"{np.mean(octv):.2f} |")
print("\nPrediction (review): median set >= 3 or a +-1 neighbour in most frames -> a d0+d2 mask cannot pin the melody.")
