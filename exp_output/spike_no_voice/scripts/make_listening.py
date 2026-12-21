"""Blind forced-choice listening sets for the spike (spec "Revised after the adversarial review").

Each comparison = 8 trials: seeds 1-4 x 2 excerpt positions (P1 3-43 s: verse 1 + first chorus lines; P2 54-94 s:
verse 2 + chorus), every take the same 40 s excerpt of the guide timeline, 0.3 s fades, loudness-matched to -18 LUFS
(pyloudnorm, integrated), 320 kbps MP3, metadata stripped, ffmpeg bitexact. Fixed seeds, no picking.
The duplicate check pairs A0 with A0 of another seed (seed pairs 1-2, 3-4, 1-3, 2-4); its "side X" is the lower seed.
At most 3 comparisons per session; trials of a session are interleaved in random order, the side (a/b) of each take
drawn at random (random.Random(20261221 + session)). Session 3 repeats S1's main comparison (CawScar vs A0) with a
fresh shuffle and fresh sides.

Writes exp_output/music_symbolic/finals/mp3_spike_no_voice/session{1,2,3}/listen_NN_{a,b}.mp3 plus an answer sheet
(answers.md, no key) per session; key in exp_output/spike_no_voice/results/listen_key.md and listen_key.json.
Usage: python make_listening.py            (needs every take; prints what is missing)
"""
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

OUT = AR.REPO / "exp_output/music_symbolic/finals/mp3_spike_no_voice"
POS = {"P1": (3.0, 43.0), "P2": (54.0, 94.0)}
SESSIONS = {
    1: [("timbre anchor", "A0K3", "A0"), ("split guide", "CawScar", "A0"), ("duplicate", "A0", "A0")],
    2: [("carrier codes, Awata start", "CcarSaw", "A0"), ("self-cover", "SELF", "A0"), ("ACE timbre ref", "TREF", "A0")],
    3: [("split guide (repeat)", "CawScar", "A0"), ("no Awata at all", "CcarScar", "A0"),
        ("old flat-guide anchor", "ANCHOR", "A0")],
}
DUP_PAIRS = [(1, 2), (3, 4), (1, 3), (2, 4)]
QUESTION = "Which of the two sounds LESS synthetic (more like a real singer)? Answer a or b for every trial; no ties."


def take(arm, seed):
    t = {s: a for s, _, a, _ in AR.takes(arm)}
    return t.get(seed)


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
    missing = [(arm, s) for comps in SESSIONS.values() for _, x, y in comps for arm in (x, y) for s in AR.SEEDS
               if take(arm, s) is None]
    if missing:
        sys.exit(f"missing takes: {sorted(set(missing))}")
    key, key_md = {}, ["# Listening key (keep away from the listener)", "",
                       f"Question: {QUESTION}", "", "Pass criterion: >= 7 of 8 trials of a comparison for one side.", ""]
    for sess, comps in SESSIONS.items():
        rng = random.Random(20261221 + sess)
        trials = []
        for name, x, y in comps:
            if name == "duplicate":
                pairs = [((x, s1), (y, s2)) for s1, s2 in DUP_PAIRS]
            else:
                pairs = [((x, s), (y, s)) for s in AR.SEEDS]
            for (ax, sx), (ay, sy) in pairs:
                for pos in POS:
                    trials.append({"comparison": name, "X": f"{ax}_s{sx}", "Y": f"{ay}_s{sy}", "pos": pos,
                                   "srcX": str(take(ax, sx)), "srcY": str(take(ay, sy))})
        rng.shuffle(trials)
        d = OUT / f"session{sess}"
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("listen_*.mp3"):
            old.unlink()
        key_md += [f"## Session {sess}", "", "| trial | comparison | a | b | position |", "|---|---|---|---|---|"]
        sheet = [f"# Session {sess}", "", QUESTION, "",
                 "Each trial: listen_NN_a.mp3 then listen_NN_b.mp3 (40 s each). Write a or b.", "",
                 "| trial | less synthetic (a/b) |", "|---|---|"]
        for i, t in enumerate(trials, 1):
            x_is_a = rng.random() < 0.5
            t["a"], t["b"] = (t["X"], t["Y"]) if x_is_a else (t["Y"], t["X"])
            sa, sb = (t["srcX"], t["srcY"]) if x_is_a else (t["srcY"], t["srcX"])
            excerpt(sa, t["pos"], d / f"listen_{i:02d}_a.mp3")
            excerpt(sb, t["pos"], d / f"listen_{i:02d}_b.mp3")
            key_md.append(f"| {i:02d} | {t['comparison']} | {t['a']} | {t['b']} | {t['pos']} |")
            sheet.append(f"| {i:02d} | |")
        key[sess] = trials
        (d / "answers.md").write_text("\n".join(sheet) + "\n")
        key_md.append("")
    (ARCH / "results/listen_key.md").write_text("\n".join(key_md) + "\n")
    (ARCH / "results/listen_key.json").write_text(json.dumps(key, indent=1))
    print({s: len(t) for s, t in key.items()}, "trials ->", OUT)


if __name__ == "__main__":
    main()
