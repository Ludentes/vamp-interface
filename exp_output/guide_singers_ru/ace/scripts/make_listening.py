"""Blind forced-choice listening set: Oktyabrina B vs Awata pexp60fixvib ACE covers, each at its best K by the measures
(results/best_k.json from summarize.py). 8 trials = seeds 1-4 x 2 excerpt positions (P1 3-43 s: verse 1 + first chorus
lines; P2 54-94 s: verse 2 + chorus), same seed on both sides, the same 40 s of the guide timeline, 0.3 s fades,
integrated loudness -18 LUFS (pyloudnorm), 320 kbps MP3, metadata stripped, ffmpeg bitexact (as
spike_no_voice/scripts/make_listening.py). Trial order shuffled and sides drawn with random.Random(20261222).
Writes exp_output/music_symbolic/finals/mp3_guide_singers_ru/listen_NN_{a,b}.mp3 + answers.md (no key);
key in exp_output/guide_singers_ru/ace/results/listen_key.{md,json} (keep it from the listener).
Oktyabrina is a private test only: these MP3s are not for publication.
Usage: python make_listening.py"""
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

OUT = AR.REPO / "exp_output/music_symbolic/finals/mp3_guide_singers_ru"
POS = {"P1": (3.0, 43.0), "P2": (54.0, 94.0)}
Q1 = "Which of the two sounds LESS synthetic (more like a real singer)?"
Q2 = "Which would you rather keep as the song's vocal (overall: voice, words, notes)?"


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
    best = json.loads((ARCH / "results/best_k.json").read_text())
    x_arm, y_arm = f"OKB_K{best['OKB']['K']}", f"AW_K{best['AW']['K']}"
    tx, ty = ({s: a for s, _, a, _ in AR.takes(arm)} for arm in (x_arm, y_arm))
    missing = [(arm, s) for arm, t in ((x_arm, tx), (y_arm, ty)) for s in AR.SEEDS if s not in t]
    if missing:
        sys.exit(f"missing takes: {missing}")
    rng = random.Random(20261222)
    trials = [{"X": f"{x_arm}_s{s}", "Y": f"{y_arm}_s{s}", "pos": p, "srcX": str(tx[s]), "srcY": str(ty[s])}
              for s in AR.SEEDS for p in POS]
    rng.shuffle(trials)
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("listen_*.mp3"):
        old.unlink()
    key_md = ["# Listening key: guide_singers_ru (keep away from the listener)", "",
              f"Comparison: {x_arm} (Oktyabrina B) vs {y_arm} (Awata pexp60fixvib); best K by results/best_k.json.",
              f"Q1: {Q1}", f"Q2: {Q2}", "Pass criterion: >= 7 of 8 trials for one side.", "",
              "| trial | a | b | position |", "|---|---|---|---|"]
    sheet = ["# Guide singers RU: Oktyabrina B vs Awata (blind)", "",
             "Each trial: listen_NN_a.mp3 then listen_NN_b.mp3 (40 s each, same seed, same excerpt, -18 LUFS).",
             "Answer a or b in each column; no ties. Notes are optional.", "", f"- Q1: {Q1}", f"- Q2: {Q2}", "",
             "| trial | Q1 less synthetic (a/b) | Q2 keep (a/b) | notes |", "|---|---|---|---|"]
    for i, t in enumerate(trials, 1):
        x_is_a = rng.random() < 0.5
        t["a"], t["b"] = (t["X"], t["Y"]) if x_is_a else (t["Y"], t["X"])
        sa, sb = (t["srcX"], t["srcY"]) if x_is_a else (t["srcY"], t["srcX"])
        excerpt(sa, t["pos"], OUT / f"listen_{i:02d}_a.mp3")
        excerpt(sb, t["pos"], OUT / f"listen_{i:02d}_b.mp3")
        key_md.append(f"| {i:02d} | {t['a']} | {t['b']} | {t['pos']} |")
        sheet.append(f"| {i:02d} | | | |")
    (OUT / "answers.md").write_text("\n".join(sheet) + "\n")
    (ARCH / "results/listen_key.md").write_text("\n".join(key_md) + "\n")
    (ARCH / "results/listen_key.json").write_text(json.dumps({"X": x_arm, "Y": y_arm, "trials": trials}, indent=1))
    print(len(trials), "trials ->", OUT, x_arm, "vs", y_arm)


if __name__ == "__main__":
    main()
