"""Slow-start metric (Kirill 2026-12-21: "First 40 seconds of very little is still weak").

Per render, added to results/score/<tag>.json as ss_* keys:
  ss_first_vocal_s      = sep_voc_first_s (Demucs stem, vocal_activity.py)
  ss_mix_rel30_db       mean power of the mix over 0-30 s, dB, minus the song's 75th-percentile 1 s-window level
  ss_mix_rel40_db       same over 0-40 s
  ss_voc_rel30_db       same on the vocal stem (relative to the stem's own p75)
  ss_voc_rel40_db
  ss_onset_ratio30      onsets/s in 0-30 s divided by onsets/s in 30 s-end (librosa onset_detect on the mix)
Closer to 0 dB and to 1.0 = less of a slow build.

Then writes results/slow_start.md: per variant medians of the slow-start numbers next to gate pass, dit, coverage
and recall (gate and pick rule from score_all.py), plus the per-render list of gate passers.

Run: exp_output/ace_pauses/scripts/uvrun.sh python -I exp_output/ace_pauses/scripts/slow_start.py [--force]
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "exp_output/ace_pauses"
sys.path.insert(0, str(Path(__file__).parent))
from score_all import passes  # noqa: E402


def win_db(y, sr, win_s=1.0):
    n = int(sr * win_s)
    k = len(y) // n
    p = np.mean(y[: k * n].reshape(k, n) ** 2, axis=1)
    return 10 * np.log10(p + 1e-12), p


def rel(y, sr, upto_s):
    db, p = win_db(y, sr)
    ref = np.percentile(db, 75)
    k = int(upto_s)
    return round(float(10 * np.log10(np.mean(p[:k]) + 1e-12) - ref), 2)


def metrics(audio, stem):
    y, sr = librosa.load(audio, sr=22050, mono=True)
    z = np.load(stem)
    v, vsr = z["v"], int(z["sr"])
    on = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    dur = len(y) / sr
    d30 = np.sum(on < 30) / 30.0
    drest = np.sum(on >= 30) / max(dur - 30, 1e-6)
    return {"ss_mix_rel30_db": rel(y, sr, 30), "ss_mix_rel40_db": rel(y, sr, 40),
            "ss_voc_rel30_db": rel(v, vsr, 30), "ss_voc_rel40_db": rel(v, vsr, 40),
            "ss_onset_ratio30": round(float(d30 / drest), 3) if drest > 0 else None}


def variant(tag):
    m = re.match(r"(?:ref_)?umka_(en|ru)(.*)_s(\d+)(?:_120s)?$", tag)
    return m.group(1), m.group(2) or "_v1_d120_ref"


def main():
    force = "--force" in sys.argv
    rows = []
    for f in sorted((A / "results/score").glob("*.json")):
        r = json.loads(f.read_text())
        stem = A / "audio/stems" / (f.stem + ".npz")
        if ("ss_mix_rel30_db" not in r or force) and stem.exists():
            r.update(metrics(r["audio"], stem))
            r["ss_first_vocal_s"] = r.get("sep_voc_first_s")
            f.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        if "ss_mix_rel30_db" in r:
            lang, var = variant(f.stem)
            rows.append({"tag": f.stem, "lang": lang, "var": var, **r, "pass": passes(r)})
    med = lambda xs: round(st.median([x for x in xs if x is not None]), 2) if any(x is not None for x in xs) else None
    out = ["| lang | variant | n | gate pass | usable (gate + no line < 0.5 cov) | median dit | median recall | median cov min | "
           "first vocal s | mix 0-30 s dB vs p75 | mix 0-40 s | vocal 0-30 s | vocal 0-40 s | onset density 0-30 s / rest |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for r in rows:
        groups.setdefault((r["lang"], r["var"]), []).append(r)
    for (lang, var), g in sorted(groups.items()):
        usable = sum(1 for r in g if r["pass"] and (r.get("lines_low_cov") or 0) == 0)
        out.append(f"| {lang} | {var} | {len(g)} | {sum(r['pass'] for r in g)} | {usable} | "
                   f"{med([r.get('dit_score') for r in g])} | {med([r['recall'] for r in g])} | "
                   f"{med([r.get('line_coverage_min') for r in g])} | {med([r['ss_first_vocal_s'] for r in g])} | "
                   f"{med([r['ss_mix_rel30_db'] for r in g])} | {med([r['ss_mix_rel40_db'] for r in g])} | "
                   f"{med([r['ss_voc_rel30_db'] for r in g])} | {med([r['ss_voc_rel40_db'] for r in g])} | "
                   f"{med([r['ss_onset_ratio30'] for r in g])} |")
    out += ["", "Usable renders (gate + no line under 0.5 coverage), best dit first:", "",
            "| tag | dit | cov min | recall | first vocal | mix 0-30 | mix 0-40 | vocal 0-30 | vocal 0-40 | onset ratio | longest vocal gap | longest silence |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ok = [r for r in rows if r["pass"] and (r.get("lines_low_cov") or 0) == 0]
    for r in sorted(ok, key=lambda r: (r["lang"], -(r.get("dit_score") or 0))):
        out.append(f"| {r['tag']} | {r.get('dit_score')} | {r.get('line_coverage_min')} | {r['recall']} | "
                   f"{r['ss_first_vocal_s']} | {r['ss_mix_rel30_db']} | {r['ss_mix_rel40_db']} | {r['ss_voc_rel30_db']} | "
                   f"{r['ss_voc_rel40_db']} | {r['ss_onset_ratio30']} | {r['sep_voc_longest_gap_s']} | {r['mix_longest_gap_s']} |")
    (A / "results/slow_start.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
