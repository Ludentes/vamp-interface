"""Deliver the picks: copy them to the finals folder and build the blind listening pack.

Input: results/picks.json, a list of {"song", "role", "label"} (role: cover | plain | runner_up | drums | anchor_good |
anchor_bad), with "audio" for anchors that are not our takes. Picks were chosen by hand from results/takes.md by the
rule in report.md (harness quality gates, then content gates, then dit_score, then recall).

Writes
- exp_output/music_symbolic/finals/umka_<song>_<role>.flac (our takes only; anchors are not copied),
- exp_output/song_spec/listening/final-v3-2026-12-21/L01.wav ... in shuffled order (seed 20261221), ratings.csv with
  the per-dimension columns of exp_output/music_eval/listening_protocol.md, and guides/<guide name>.wav (to judge
  "melody" on cover takes; the guides do not reveal which take is which),
- exp_output/song_spec/listening/_keys/final-v3-2026-12-21.json (git-ignored): id -> label, song, role, sha256.
"""
import hashlib
import json
import random
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
A = REPO / "exp_output/final_v3"
FINALS = REPO / "exp_output/music_symbolic/finals"
PACK = REPO / "exp_output/song_spec/listening/final-v3-2026-12-21"
KEYS = REPO / "exp_output/song_spec/listening/_keys/final-v3-2026-12-21.json"
COLS = ["id", "words", "lines_ok (y/n)", "lines_note", "melody", "opening", "pauses", "pitch_height", "echo",
        "metallic", "clicks", "overall", "notes"]


def to_wav(src: Path, dst: Path) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ar", "44100", "-c:a", "pcm_s16le",
                    str(dst)], check=True)


def main() -> None:
    picks = json.loads((A / "results/picks.json").read_text())
    PACK.mkdir(parents=True, exist_ok=True)
    (PACK / "guides").mkdir(exist_ok=True)
    KEYS.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    for p in picks:
        if p["role"].startswith("anchor"):
            audio = REPO / p["audio"]
        else:
            meta = json.loads((A / "takes" / f"{p['label']}.json").read_text())
            audio = Path(meta["audio"])
            dst = FINALS / f"umka_{p['song']}_{p['role']}.flac"
            shutil.copyfile(audio, dst)
            p["finals_file"] = str(dst.relative_to(REPO))
            if meta.get("guide"):
                g = json.loads((REPO / meta["guide"]).read_text())
                gw = PACK / "guides" / f"{g['name']}.wav"
                if not gw.exists():
                    to_wav(Path(g["audio"]), gw)
        entries.append((p, audio))
    random.Random(20261221).shuffle(entries)
    key = {}
    for i, (p, audio) in enumerate(entries, 1):
        lid = f"L{i:02d}"
        to_wav(audio, PACK / f"{lid}.wav")
        key[lid] = {**p, "audio": str(audio.relative_to(REPO)) if audio.is_relative_to(REPO) else str(audio),
                    "sha256": hashlib.sha256(audio.read_bytes()).hexdigest()}
    KEYS.write_text(json.dumps(key, indent=1, ensure_ascii=False))
    (PACK / "ratings.csv").write_text(",".join(COLS) + "\n" + "".join(f"L{i:02d}" + "," * (len(COLS) - 1) + "\n"
                                                                     for i in range(1, len(entries) + 1)))
    print(json.dumps({k: (v["song"], v["role"]) for k, v in key.items()}, indent=0))


if __name__ == "__main__":
    main()
