"""Listening clips of the first verse of each RU guide (the full-length guide audio ACE receives), 320 kbps MP3,
metadata stripped, neutral file names guide_<letter>.mp3; the key (which arm is which) goes to
results/listen_key.md, not into the file names. The verse ends at the breath before the first chorus note ("умка");
the cut is mapped from the vocal timeline (openutau/vocal.phonemes.json) to the guide timeline with the guide's
first_note_s. Usage: python3 make_listen_clips.py LABEL=BUILD_DIR=GUIDE_JSON [...]"""
import json, subprocess, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]
OUT = A / "listen"; OUT.mkdir(exist_ok=True)
key = ["| clip | arm | guide audio | clip seconds |", "|---|---|---|---|"]
for k, arg in enumerate(sys.argv[1:]):
    lab, build, gj = arg.split("=")
    notes = json.loads((Path(build) / "openutau/vocal.phonemes.json").read_text())["notes"]
    g = json.loads(Path(gj).read_text())
    off = notes[0]["note_ms"] / 1000 - g["first_note_s"]
    chorus = next(n for n in notes if n["Lyric"].lower().startswith("умка"))
    end = round(chorus["note_ms"] / 1000 - off - 0.35, 2)
    dst = OUT / f"guide_{chr(ord('a') + k)}.mp3"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", g["audio"], "-t", str(end), "-af",
                    f"afade=t=out:st={end - 0.3}:d=0.3", "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a",
                    "+bitexact", "-codec:a", "libmp3lame", "-b:a", "320k", str(dst)], check=True)
    key.append(f"| {dst.name} | {lab} | {g['audio'].split('/vamp-interface/')[-1]} | 0-{end} |")
(A / "results/listen_key.md").write_text("\n".join(key) + "\n")
print("\n".join(key))
