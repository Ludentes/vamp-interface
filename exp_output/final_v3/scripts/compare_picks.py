"""Harness numbers for the picks (results/picks.json) next to the older finals (exp_output/music_eval/results/baseline).
Cover picks also get the kappa re-measured against the breath-free score MIDI (results/picks_sung/, review r2 M1).
Writes results/picks_vs_old.md."""
import json
from pathlib import Path

A = Path(__file__).resolve().parents[1]
BASE = A.parents[0] / "music_eval/results/baseline"
COLS = [("recall", "intelligibility.word_recall", "{:.2f}"), ("kappa", "melody.dtw_kappa", "{:.2f}"),
        ("gap s", "structure.longest_vocal_gap_s", "{:.1f}"), ("dead s", "structure.longest_dead_air_s", "{:.1f}"),
        ("first s", "start.first_vocal_s", "{:.1f}"), ("start dB", "start.start_mix_rel_db_40", "{:.1f}"),
        ("decay ms", "room.decay_ms", "{:.0f}"), ("late ms", "room.decay_ms_late", "{:.0f}"),
        ("ring dB", "timbre.peak_ringing_db", "{:.1f}"), ("f0 med", "register.f0_median_midi", "{:.1f}"),
        ("skipped", "completeness.skipped_lines", "{:.0f}")]


def get(d, path):
    for k in path.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d


def row(name, d, kappa_sung=None):
    cells = []
    for title, path, fmt in COLS:
        v = get(d["dims"], path)
        s = "-" if v is None else fmt.format(v)
        if title == "kappa" and kappa_sung is not None:
            s += f" ({kappa_sung:.2f})"
        cells.append(s)
    fq = ",".join(d["gates"].get("failed_quality", [])) or "-"
    return f"| {name} | " + " | ".join(cells) + f" | {fq} |"


out = ["| take | " + " | ".join(c[0] for c in COLS) + " | failed quality |", "|" + "---|" * (len(COLS) + 2)]
for p in json.loads((A / "results/picks.json").read_text()):
    if p["role"].startswith("anchor"):
        continue
    d = json.loads((A / "results/harness" / f"{p['label']}.json").read_text())
    s = A / "results/picks_sung" / f"{p['label']}__sung.json"
    ks = get(json.loads(s.read_text())["dims"], "melody.dtw_kappa") if s.exists() else None
    out.append(row(f"{p['song']} {p['role']}", d, ks))
for j in sorted(BASE.glob("*.json")):
    out.append(row(f"older: {j.stem}", json.loads(j.read_text())))
text = "kappa in brackets: against the breath-free score MIDI (review r2 M1).\n\n" + "\n".join(out) + "\n"
(A / "results/picks_vs_old.md").write_text(text)
print(text)
