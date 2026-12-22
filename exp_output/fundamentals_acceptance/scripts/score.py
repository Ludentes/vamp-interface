"""(Copied from exp_output/guide_pitch_p1/scripts/score.py; only the repo depth changed.) Run the music_eval harness (v1.4, unchanged) on spike takes matching a glob.
Usage: python score.py GLOB [--score-override MIDI] [--out results/harness] [--suffix _x]
Each row: label = tag (+suffix), audio, lang, lyrics = the take's lyric file, score = the take's guide score MIDI
(breath-free) or --score-override. Writes results/batch_<name>.csv and harness JSONs to --out."""
import argparse, csv, json, subprocess, sys
from pathlib import Path
import os
ARCH = Path(os.environ["COVER_ARCH"]).resolve()
REPO = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("glob")
ap.add_argument("--score-override", default=None)
ap.add_argument("--out", default=str(ARCH / "results/harness"))
ap.add_argument("--suffix", default="")
a = ap.parse_args()
rows = []
for f in sorted((ARCH / "takes").glob(f"{a.glob}.json")):
    m = json.loads(f.read_text())
    if m.get("status") != "success":
        continue
    label = m["tag"] + a.suffix
    if (Path(a.out) / f"{label}.json").exists():
        continue
    rows.append({"label": label, "audio": m["audio"], "lang": m["lang"], "lyrics": m["lyrics_file"],
                 "score": a.score_override or m["score_midi"]})
if not rows:
    print("nothing to score"); sys.exit(0)
lst = ARCH / "results" / f"batch_{a.glob.replace('*', 'X')}{a.suffix}.csv"
with lst.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["label", "audio", "lang", "lyrics", "score"]); w.writeheader(); w.writerows(rows)
print(len(rows), "rows ->", lst, flush=True)
cmd = ["systemd-run", "--user", "--scope", "-p", "MemoryMax=24G", "bash", str(REPO / "scripts/music_eval/uvrun.sh"),
       "python", "-m", "scripts.music_eval.evaluate", "--batch", str(lst), "--out-dir", a.out]
sys.exit(subprocess.run(cmd, cwd=REPO, stdout=open(ARCH / "logs/harness.log", "a"), stderr=subprocess.STDOUT).returncode)
