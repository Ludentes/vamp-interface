"""Per-cell and per-take tables from the harness results (results/harness/results.csv) + AAS dit_score.

A cell = the take tag without its seed. Quality pass = harness gates.failed_quality empty (content gates, i.e. a
skipped/repeated line, are reported separately as in the harness report). Ranking within a song and mode (the pick
rule, see key()): number of failed validated gates, content pass, number of failed provisional gates, dit_score,
word recall.
Usage: python tables.py [--takes]  -> prints markdown; writes results/cells.md and results/takes.md
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

ARCH = Path(__file__).resolve().parents[1]
def load(label_json: Path) -> dict:
    d = json.loads(label_json.read_text())
    flat = {}

    def walk(x, pre):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{pre}.{k}" if pre else k)
        elif not isinstance(x, list):
            flat[pre] = x
    walk(d.get("dims", {}), "")
    g = d.get("gates", {})
    return {"label": label_json.stem, "flat": flat, "fq": g.get("failed_quality", []), "fa": g.get("failed", [])}


def f(r, k):
    v = r["flat"].get(k)
    return float(v) if isinstance(v, (int, float)) else None


def dit(label):
    p = ARCH / "aas" / f"{label}.json"
    return json.loads(p.read_text()).get("dit_score") if p.exists() else None


def med(xs, fmt="{:.2f}"):
    xs = [x for x in xs if x is not None]
    return fmt.format(st.median(xs)) if xs else "-"


take_rows = []
for j in sorted((ARCH / "results/harness").glob("*.json")):
    r = load(j)
    if not (ARCH / "takes" / f"{r['label']}.json").exists() and not r["label"].startswith("ref_"):
        continue
    fq = r["fq"]
    take_rows.append({"label": r["label"], "cell": re.sub(r"_s\d+$", "", r["label"]),
                      "song": "_".join(r["label"].split("_")[:3]), "fq": fq,   # song + mode: plain takes have no
                      # score MIDI, so no melody gate; rank plain and cover separately (review r2 M2)
                      "content": [x for x in r["fa"] if x not in fq],
                      "recall": f(r, "intelligibility.word_recall"), "kappa": f(r, "melody.dtw_kappa"),
                      "gap": f(r, "structure.longest_vocal_gap_s"), "first": f(r, "start.first_vocal_s"),
                      "start": f(r, "start.start_mix_rel_db_40"), "late": f(r, "room.decay_ms_late"),
                      "early": f(r, "room.decay_ms_early"), "ring": f(r, "timbre.peak_ringing_db"),
                      "p50": f(r, "register.f0_median_midi"), "skip": f(r, "completeness.skipped_lines"),
                      "rep": f(r, "completeness.repeated_lines"), "dead": f(r, "structure.longest_dead_air_s"),
                      "clicks": f(r, "artifacts.clicks"), "dit": dit(r["label"])})

cells = {}
for t in take_rows:
    cells.setdefault(t["cell"], []).append(t)
out = ["| cell | n | quality pass | +content pass | med recall | med kappa | med gap s | med first s | med start dB | "
       "med late ms | med ring dB | med f0 MIDI | med dit |", "|" + "---|" * 13]
for c, ts in sorted(cells.items()):
    q = [t for t in ts if not t["fq"]]
    out.append(f"| {c} | {len(ts)} | {len(q)} | {sum(1 for t in q if not t['content'])} | "
               f"{med([t['recall'] for t in ts])} | {med([t['kappa'] for t in ts])} | {med([t['gap'] for t in ts], '{:.1f}')} | "
               f"{med([t['first'] for t in ts], '{:.1f}')} | {med([t['start'] for t in ts], '{:.1f}')} | "
               f"{med([t['late'] for t in ts], '{:.0f}')} | {med([t['ring'] for t in ts], '{:.1f}')} | "
               f"{med([t['p50'] for t in ts], '{:.1f}')} | {med([t['dit'] for t in ts], '{:.3f}')} |")
(ARCH / "results/cells.md").write_text("\n".join(out) + "\n")
print("\n".join(out))


# Gates the harness validated against listening (music_eval v1.4); the rest of failed_quality is provisional.
VALIDATED = {"intelligibility_en", "melody_shape", "longest_vocal_gap", "dead_air", "first_vocal", "reverb_decay",
             "reverb_late", "metallic_ringing"}


def key(t):
    """No take passes every quality gate (round 1), so rank by how many fail: validated gates first, then a content
    failure (skipped/repeated line), then provisional gates, then dit_score, then recall."""
    nv = sum(g in VALIDATED for g in t["fq"])
    return (nv, bool(t["content"]), len(t["fq"]) - nv, -(t["dit"] or 0), -(t["recall"] or 0))


tout = ["| song | rank | take | failed quality | content | recall | kappa | gap | first | start dB | late ms | ring | f0 | dit |",
        "|" + "---|" * 14]
for song in sorted({t["song"] for t in take_rows}):
    ts = sorted([t for t in take_rows if t["song"] == song], key=key)
    for i, t in enumerate(ts[:8]):
        fm = lambda x, s="{:.2f}": "-" if x is None else s.format(x)  # noqa: E731
        tout.append(f"| {song} | {i + 1} | {t['label']} | {','.join(t['fq']) or '-'} | {','.join(t['content']) or '-'} | "
                    f"{fm(t['recall'])} | {fm(t['kappa'])} | {fm(t['gap'], '{:.1f}')} | {fm(t['first'], '{:.1f}')} | "
                    f"{fm(t['start'], '{:.1f}')} | {fm(t['late'], '{:.0f}')} | {fm(t['ring'], '{:.1f}')} | "
                    f"{fm(t['p50'], '{:.1f}')} | {fm(t['dit'], '{:.3f}')} |")
(ARCH / "results/takes.md").write_text("\n".join(tout) + "\n")
if "--takes" in sys.argv:
    print("\n".join(tout))
