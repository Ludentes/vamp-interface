"""MP3 set for listening: the top 3 covers per language from results/picks.json plus a plain-ACE baseline per language
(the plain take ranked first by the same rule, kappa aside: no skipped lines first, fewest failed gates, then recall).
320 kbps, metadata stripped, ffmpeg bitexact; neutral filenames. Writes the set to
exp_output/music_symbolic/finals/mp3_electro_swing/ and the take mapping to results/mp3_set.json.
Usage: python make_mp3.py"""
import glob
import json
import subprocess
from pathlib import Path

A = Path(__file__).resolve().parents[1]
REPO = A.parents[2]
OUT = REPO / "exp_output/music_symbolic/finals/mp3_electro_swing"
OUT.mkdir(parents=True, exist_ok=True)
picks = json.loads((A / "results/picks.json").read_text())


def plain_pick(lang):
    rows = []
    for f in glob.glob(str(A / "results/harness/*plain*.json")):
        d = json.load(open(f))
        if not (d["label"].startswith(f"plain_{lang}") or d["label"].startswith(f"spike1_plain_{lang}")):
            continue
        D, ch = d["dims"], d["gates"]["checks"]
        rows.append({"label": d["label"], "audio": d["file"], "skipped": D["completeness"]["skipped_lines"],
                     "kappa": D["melody"]["dtw_kappa"], "recall": D["intelligibility"]["word_recall"],
                     "failed_gate": [k for k, v in ch.items() if v["tier"] == "gate" and not v["pass"]]})
    rows.sort(key=lambda x: (x["skipped"] > 0, len(x["failed_gate"]), -x["recall"]))
    return rows[0]


def mp3(src, dst):
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", src, "-map_metadata", "-1",
                    "-fflags", "+bitexact", "-flags:a", "+bitexact", "-codec:a", "libmp3lame", "-b:a", "320k",
                    str(dst)], check=True)


out = {}
for lang in ("en", "ru"):
    sel = [(f"electro_swing_{lang}_{i}.mp3", r) for i, r in enumerate(picks[lang][:3], 1)]
    sel.append((f"electro_swing_{lang}_plain.mp3", plain_pick(lang)))
    for name, r in sel:
        mp3(r["audio"], OUT / name)
        out[name] = {k: r.get(k) for k in ("label", "audio", "skipped", "kappa", "note_hits", "recall", "ring_db",
                                           "push_kept", "swing_mix", "voc_mfcc", "failed_gate", "failed_provisional")}
        print(name, r["label"])
(A / "results/mp3_set.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
