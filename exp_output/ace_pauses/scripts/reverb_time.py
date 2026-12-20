"""Vocal reverb over time (Kirill on the RU 66 s pick: "a bit much on reverb closer to the end").

On the Demucs vocal stem (audio/stems/<tag>.npz, from vocal_activity.py), 20 ms frames, level in dB:
- offset decay: at every sharp syllable/phrase end (frame level within 15 dB of the stem's p90, and a drop of
  >= 6 dB over the next 60 ms), decay_db = level at the offset minus the mean level 160-340 ms later. A dry
  vocal falls further (large decay); reverb keeps the tail up (small decay).
- mod: in each 10 s window with vocal, p90 minus p10 of the frame levels inside singing (frames within 30 dB
  of the stem's p99); reverb fills the dips between syllables and lowers it. Early/late = first/last two windows.
- floor: in each 10 s window that has vocal, p10 minus p90 of the frame levels (reverb fills the gaps between
  syllables, so the floor rises toward 0).
Per 10 s window: n offsets, median decay, floor. Song summary: median decay over all offsets, over the first
and last 20 s of vocal (first vocal frame .. +20 s, last vocal frame -20 s ..), and their difference
(rv_decay_late_minus_early_db; negative = more reverb late). Written to results/score/<tag>.json as rv_* keys;
results/reverb_time.md has per-variant medians and the per-window rows for named songs.

The decay is measured on a separated stem: separation leakage and the model's own smear set a floor, so the
numbers are for comparing renders with each other, not absolute RT60.

Run: exp_output/ace_pauses/scripts/uvrun.sh python -I exp_output/ace_pauses/scripts/reverb_time.py [--force] [tag ...]
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "exp_output/ace_pauses"
HOP = 0.02


def frames_db(v, sr):
    n = int(sr * HOP)
    k = len(v) // n
    return 10 * np.log10(np.mean(v[: k * n].reshape(k, n) ** 2, axis=1) + 1e-12)


def analyse(v, sr):
    d = frames_db(v, sr)
    p90 = np.percentile(d, 90)
    active = d > np.percentile(d, 99) - 30
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return None
    t0, t1 = idx[0] * HOP, idx[-1] * HOP
    offs = []
    for t in range(1, len(d) - 18):
        if d[t] > p90 - 15 and d[t] - d[t + 3] >= 6 and d[t - 1] - d[t] < 3:
            if offs and t - offs[-1][0] < 10:  # one offset per 200 ms
                continue
            offs.append((t, float(d[t] - np.mean(d[t + 8:t + 18]))))
    times = np.array([o[0] * HOP for o in offs])
    dec = np.array([o[1] for o in offs])
    wins = []
    for w0 in np.arange(0, len(d) * HOP, 10.0):
        sel = (times >= w0) & (times < w0 + 10)
        fd = d[int(w0 / HOP): int((w0 + 10) / HOP)]
        fa = active[int(w0 / HOP): int((w0 + 10) / HOP)]
        wins.append({"t": float(w0), "n_off": int(sel.sum()),
                     "decay_db": round(float(np.median(dec[sel])), 2) if sel.sum() >= 3 else None,
                     "floor_db": round(float(np.percentile(fd, 10) - np.percentile(fd, 90)), 2) if fa.mean() > 0.3 else None,
                     # level modulation inside singing only (frames within 30 dB of the stem's p99): reverb smooths it
                     "mod_db": round(float(np.percentile(fd[fa], 90) - np.percentile(fd[fa], 10)), 2) if fa.mean() > 0.3 else None})
    early = dec[(times >= t0) & (times < t0 + 20)]
    late = dec[(times > t1 - 20) & (times <= t1)]
    med = lambda x: round(float(np.median(x)), 2) if len(x) >= 3 else None
    r = {"rv_decay_db": med(dec), "rv_decay_early_db": med(early), "rv_decay_late_db": med(late), "rv_n_offsets": len(dec),
         "rv_windows": wins}
    r["rv_decay_late_minus_early_db"] = (round(r["rv_decay_late_db"] - r["rv_decay_early_db"], 2)
                                         if r["rv_decay_late_db"] is not None and r["rv_decay_early_db"] is not None else None)
    md = [w["mod_db"] for w in wins if w["mod_db"] is not None]
    r["rv_mod_early_db"] = round(float(np.mean(md[:2])), 2) if len(md) >= 2 else None
    r["rv_mod_late_db"] = round(float(np.mean(md[-2:])), 2) if len(md) >= 2 else None
    fl = [w["floor_db"] for w in wins if w["floor_db"] is not None]
    r["rv_floor_early_db"] = round(float(np.mean(fl[:2])), 2) if len(fl) >= 2 else None
    r["rv_floor_late_db"] = round(float(np.mean(fl[-2:])), 2) if len(fl) >= 2 else None
    return r


def variant(tag):
    m = re.match(r"(?:ref_)?umka_(en|ru)(.*)_s(\d+)(?:_120s)?$", tag)
    return m.group(1), m.group(2) or "_v1_d120_ref"


def main():
    force = "--force" in sys.argv
    named = [a for a in sys.argv[1:] if not a.startswith("--")]
    rows = []
    for f in sorted((A / "results/score").glob("*.json")):
        r = json.loads(f.read_text())
        stem = A / "audio/stems" / (f.stem + ".npz")
        if ("rv_decay_db" not in r or force) and stem.exists():
            z = np.load(stem)
            res = analyse(z["v"], int(z["sr"]))
            if res:
                r.update(res)
                f.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        if "rv_decay_db" in r:
            rows.append((f.stem, r))
    med = lambda xs: round(st.median([x for x in xs if x is not None]), 2) if any(x is not None for x in xs) else None
    out = ["| lang | variant | n | median decay dB (all) | early 20 s | late 20 s | late - early | floor early | floor late | mod early | mod late |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for tag, r in rows:
        groups.setdefault(variant(tag), []).append(r)
    for (lang, var), g in sorted(groups.items()):
        out.append(f"| {lang} | {var} | {len(g)} | {med([r['rv_decay_db'] for r in g])} | {med([r['rv_decay_early_db'] for r in g])} | "
                   f"{med([r['rv_decay_late_db'] for r in g])} | {med([r['rv_decay_late_minus_early_db'] for r in g])} | "
                   f"{med([r['rv_floor_early_db'] for r in g])} | {med([r['rv_floor_late_db'] for r in g])} | {med([r.get('rv_mod_early_db') for r in g])} | {med([r.get('rv_mod_late_db') for r in g])} |")
    for tag, r in rows:
        if tag in named:
            out += ["", f"{tag}: decay {r['rv_decay_db']} dB (early {r['rv_decay_early_db']}, late {r['rv_decay_late_db']})", "",
                    "| window s | offsets | median decay dB | floor dB | mod dB |", "|---|---|---|---|---|"]
            out += [f"| {w['t']:.0f}-{w['t'] + 10:.0f} | {w['n_off']} | {w['decay_db']} | {w['floor_db']} | {w.get('mod_db')} |" for w in r["rv_windows"]]
    (A / "results/reverb_time.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
