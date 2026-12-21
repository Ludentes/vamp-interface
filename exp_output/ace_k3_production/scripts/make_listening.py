"""Blind forced-choice listening set: K=3 vs K=2 ACE covers on the production cell (after guide_singers_ru/ace/scripts/
make_listening.py). Built because the pre-registered rule kept K=2 on narrow, single-seed failures while K=3 won every
melody measure and raised the accompaniment-copy flag in both songs (report.md, *Decision*).
8 trials: 4 RU (v3b_ru_c1f) + 4 EN (v3b_en_r1f). Per song 4 of the 8 seeds drawn with random.Random(20261221), two at
P1 (3-43 s: verse 1 + first chorus lines) and two at P2 (54-94 s: verse 2 + chorus); same seed and the same 40 s of the
guide timeline on both sides, 0.3 s fades, integrated loudness -18 LUFS (pyloudnorm), 320 kbps MP3, metadata stripped,
ffmpeg bitexact. Trial order shuffled and sides drawn with the same rng.
Writes exp_output/music_symbolic/finals/mp3_k3_ab/listen_NN_{a,b}.mp3 + answers.md + README.md (no key); key in
exp_output/ace_k3_production/results/listen_key.{md,json} (keep it from the listener).
Usage: .venv-music/bin/python -I exp_output/ace_k3_production/scripts/make_listening.py"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

ARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARCH / "scripts"))
import arms as AR  # noqa: E402

OUT = AR.REPO / "exp_output/music_symbolic/finals/mp3_k3_ab"
POS = {"P1": (3.0, 43.0), "P2": (54.0, 94.0)}
Q = ["Which would you rather keep as the song (overall: voice, words, notes, piano)?",
     "Which VOICE sounds less synthetic (more like a real singer)?",
     "Which PIANO / accompaniment sounds more natural (less like a synthetic backing track)?"]


def excerpt(src, pos, dst):
    a, b = POS[pos]
    x, sr = sf.read(src, always_2d=True)
    y = x[int(a * sr):int(b * sr)].copy()
    nf = int(0.3 * sr)
    ramp = np.linspace(0, 1, nf)[:, None]
    y[:nf] *= ramp
    y[-nf:] *= ramp[::-1]
    meter = pyln.Meter(sr)
    y = pyln.normalize.loudness(y, meter.integrated_loudness(y), -18.0)
    peak = np.max(np.abs(y))
    if peak > 0.99:
        y *= 0.99 / peak
    with tempfile.NamedTemporaryFile(suffix=".wav") as tf:
        sf.write(tf.name, y.astype(np.float32), sr)
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", tf.name, "-map_metadata", "-1",
                        "-fflags", "+bitexact", "-flags:a", "+bitexact", "-codec:a", "libmp3lame", "-b:a", "320k",
                        str(dst)], check=True)


def main():
    rng = random.Random(20261221)
    trials = []
    for song in ("RU", "EN"):
        t2, t3 = ({s: a for s, _, a, _ in AR.takes(f"{song}_K{k}")} for k in (2, 3))
        seeds = sorted(rng.sample(sorted(set(t2) & set(t3)), 4))
        for s, pos in zip(seeds, ["P1", "P2", "P1", "P2"]):
            trials.append({"song": song, "seed": s, "pos": pos, "K3": f"{song}_K3_s{s}", "K2": f"{song}_K2_s{s}",
                           "srcK3": str(t3[s]), "srcK2": str(t2[s])})
    rng.shuffle(trials)
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("listen_*.mp3"):
        old.unlink()
    key = ["# Listening key: ace_k3_production K=3 vs K=2 (keep away from the listener)", "",
           *[f"Q{i}: {q}" for i, q in enumerate(Q, 1)], "Pass criterion: >= 7 of 8 trials for one side (per question).",
           "", "| trial | song | seed | position | a | b |", "|---|---|---|---|---|---|"]
    sheet = ["# K=3 vs K=2 covers (blind)", "",
             "Each trial: listen_NN_a.mp3 then listen_NN_b.mp3 (40 s each, same song, same seed, same excerpt, "
             "-18 LUFS). Trials 1-8 mix the Russian and the English song.",
             "Answer a or b in each column; no ties. Notes are optional.", "",
             *[f"- Q{i}: {q}" for i, q in enumerate(Q, 1)], "",
             "| trial | Q1 keep (a/b) | Q2 voice less synthetic (a/b) | Q3 piano more natural (a/b) | notes |",
             "|---|---|---|---|---|"]
    for i, t in enumerate(trials, 1):
        k3_is_a = rng.random() < 0.5
        t["a"], t["b"] = (t["K3"], t["K2"]) if k3_is_a else (t["K2"], t["K3"])
        sa, sb = (t["srcK3"], t["srcK2"]) if k3_is_a else (t["srcK2"], t["srcK3"])
        excerpt(sa, t["pos"], OUT / f"listen_{i:02d}_a.mp3")
        excerpt(sb, t["pos"], OUT / f"listen_{i:02d}_b.mp3")
        key.append(f"| {i:02d} | {t['song']} | {t['seed']} | {t['pos']} | {t['a']} | {t['b']} |")
        sheet.append(f"| {i:02d} | | | | |")
    (OUT / "answers.md").write_text("\n".join(sheet) + "\n")
    (OUT / "README.md").write_text(
        "# mp3_k3_ab: K=3 vs K=2 ACE covers, blind A/B (2026-12-21)\n\n"
        "Production cover cell (cs 1.0, capA_dry, Awata guides with pitch model: RU pexp60fixvib, EN pexp100vib), "
        "noised start at step 2 (K=2, current production) vs step 3 (K=3). Songs v3b_ru_c1f and v3b_en_r1f.\n"
        "8 trials (4 RU, 4 EN), same seed and same 40 s on both sides, -18 LUFS, 320 kbps. Fill `answers.md`; the "
        "key is in `exp_output/ace_k3_production/results/listen_key.md` (do not open it before answering). Score: "
        "`python3 exp_output/ace_k3_production/scripts/score_listening.py`.\n"
        "Why: the measures favour K=3 on notes and words, the pre-registered rule kept K=2 on narrow single-seed "
        "failures, and K=3's accompaniment is measurably closer to the guide's synthetic backing. Details: "
        "`docs/research/2026-12-21-ace-k3-production.md`. Audio is git-ignored.\n")
    (ARCH / "results/listen_key.md").write_text("\n".join(key) + "\n")
    (ARCH / "results/listen_key.json").write_text(json.dumps({"questions": Q, "trials": trials}, indent=1))
    print(len(trials), "trials ->", OUT)


if __name__ == "__main__":
    main()
