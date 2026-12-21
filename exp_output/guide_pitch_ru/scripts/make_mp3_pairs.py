"""Blind A/B MP3 pairs: one pair per pitched arm, the arm's pick (summarize_takes.py rule, results/picks_ru.json) vs
the baseline take on the same seed. 320 kbps, metadata stripped, neutral names pairN_A / pairN_B; which side is the
pitched take is drawn with random.Random(20261221) and written to results/mp3_pairs_key_ru.md (keep it away from the
listener). Usage: python3 make_mp3_pairs.py"""
import json, random, subprocess
from pathlib import Path
A = Path(__file__).resolve().parents[1]
REPO = A.parents[1]
OUT = REPO / "exp_output/music_symbolic/finals/mp3_guide_pitch_ru"
OUT.mkdir(parents=True, exist_ok=True)
picks = json.loads((A / "results/picks_ru.json").read_text())
rng = random.Random(20261221)
key = ["| pair | A | B | seed |", "|---|---|---|---|"]
for n, arm in enumerate(("pexp60fix", "pexp60fixvib"), 1):
    p = picks[arm][0]; seed = p["seed"]
    pitched = json.loads((A / "takes" / f"{p['label']}.json").read_text())["audio"]
    base_lab = f"v3b_ru_c1f_full_ru_acute_capA_dry_cs1.00_ns2_s{seed}"
    base = json.loads((REPO / "exp_output/ace_ru_cover/takes" / f"{base_lab}.json").read_text())["audio"]
    sides = [(f"{arm} ({p['label']})", pitched), (f"baseline ({base_lab})", base)]
    if rng.random() < 0.5:
        sides.reverse()
    for (desc, src), s in zip(sides, "AB"):
        dst = OUT / f"ru_guide_pitch_pair{n}_{s}.mp3"
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", src, "-map_metadata", "-1",
                        "-fflags", "+bitexact", "-flags:a", "+bitexact", "-codec:a", "libmp3lame", "-b:a", "320k",
                        str(dst)], check=True)
    key.append(f"| pair{n} | {sides[0][0]} | {sides[1][0]} | {seed} |")
(A / "results/mp3_pairs_key_ru.md").write_text("\n".join(key) + "\n")
print("\n".join(key))
