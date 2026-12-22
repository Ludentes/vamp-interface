"""Listening set for the fundamentals acceptance covers (pattern of electro_swing/acceptance/scripts/make_ab.py).
Per song: one blind K=2 vs K=3 pair (best seed of each K by results/picks.json, main cell only), a 0-40 s excerpt,
0.3 s fades, gain-matched to -16 LUFS, 320 kbps MP3, metadata stripped, sides shuffled (key in results/pairs_key.md,
not in the folder names); plus the best take overall per song as a full-length MP3 (also -16 LUFS).
Usage: python make_pairs.py   (reads picks.json of each song; writes exp_output/music_symbolic/finals/mp3_fundamentals/)"""
import json, random, subprocess, tempfile
from pathlib import Path
import numpy as np, pyloudnorm as pyln, soundfile as sf

F = Path(__file__).resolve().parents[1]
REPO = F.parents[1]
OUT = REPO / "exp_output/music_symbolic/finals/mp3_fundamentals"
OUT.mkdir(parents=True, exist_ok=True)
T0, T1, FADE, LUFS = 0.0, 40.0, 0.3, -16.0
rng = random.Random(20261222)


def mp3(y, sr, dst):
    loud = pyln.Meter(sr).integrated_loudness(y)
    y = y * 10 ** ((LUFS - loud) / 20)
    with tempfile.TemporaryDirectory() as td:
        w = Path(td) / "x.wav"
        sf.write(w, y.astype(np.float32), sr, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(w), "-map_metadata", "-1", "-fflags",
                        "+bitexact", "-flags:a", "+bitexact", "-codec:a", "libmp3lame", "-b:a", "320k", str(dst)], check=True)
    return round(loud, 2), round(float(np.max(np.abs(y))), 3)


def excerpt(audio, dst):
    y, sr = sf.read(audio, always_2d=True)
    y = y[int(T0 * sr):int(T1 * sr)].copy()
    f = int(FADE * sr)
    ramp = np.linspace(0, 1, f)[:, None]
    y[:f] *= ramp
    y[-f:] *= ramp[::-1]
    return mp3(y, sr, dst)


key = {}
lines = ["| song | trial | A | B |", "|---|---|---|---|"]
sel = {}
for song in ("blues", "jazz", "modal"):
    rows = json.loads((F / song / "cover/results/picks.json").read_text())
    main = [r for r in rows if r["label"].startswith(f"cov_{song}_k")]
    best = {K: next(r for r in main if r["K"] == K) for K in (2, 3)}
    pair = [best[2], best[3]]
    rng.shuffle(pair)
    for side, r in zip("AB", pair):
        excerpt(r["audio"], OUT / f"pair_{song}_{side}.mp3")
    lines.append(f"| {song} | pair | {pair[0]['label']} (K={pair[0]['K']}) | {pair[1]['label']} (K={pair[1]['K']}) |")
    top = rows[0]
    y, sr = sf.read(top["audio"], always_2d=True)
    mp3(y, sr, OUT / f"best_{song}.mp3")
    lines.append(f"| {song} | best overall | {top['label']} (K={top['K']}) | |")
    sel[song] = {"pair_A": pair[0]["label"], "pair_B": pair[1]["label"], "best": top["label"]}
(F / "pairs_key.md").write_text("Key for the blind K=2 vs K=3 pairs (keep out of the listening folder).\n\n" + "\n".join(lines) + "\n")
(F / "pairs_selection.json").write_text(json.dumps(sel, indent=1))
print("\n".join(lines))
