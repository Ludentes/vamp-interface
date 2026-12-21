"""Per-arm medians of the note-level check (results/take_note_hits_ru.json) and the guide-copy check
(results/guide_leak.json, own guide and _vsbase = the baseline guide), with per-seed values.
Usage: python3 note_hits_leak_table.py -> results/takes_ru_notes_leak.md"""
import json, statistics as st
from pathlib import Path
A = Path(__file__).resolve().parents[1]
H = json.loads((A / "results/take_note_hits_ru.json").read_text())
L = json.loads((A / "results/guide_leak.json").read_text())
cell = "ru_acute_capA_dry_cs1.00_ns2"
out = ["| arm | note hits median (s1-s4) | voiced share | vocal sim / MFCC dist to own guide | to baseline guide |",
       "|---|---|---|---|---|"]
for arm in ("base", "pexp60fix", "pexp60fixvib"):
    tags = [f"v3b_ru_c1f_{'' if arm == 'base' else arm + '_'}full_{cell}_s{s}" for s in range(1, 5)]
    h = [H[t]["hit_share"] for t in tags]; v = [H[t]["voiced_share"] for t in tags]
    own = [L[t] for t in tags]; vb = [L.get(t + "_vsbase") for t in tags]
    f = lambda xs, k: f"{st.median([x[k] for x in xs]):.3f}" if all(xs) else "-"
    out.append(f"| {arm} | {st.median(h):.3f} ({', '.join(f'{x:.3f}' for x in h)}) | {st.median(v):.3f} | "
               f"{f(own, 'voc_sim')} / {st.median([x['voc_mfcc_dist'] for x in own]):.1f} | "
               + (f"{f(vb, 'voc_sim')} / {st.median([x['voc_mfcc_dist'] for x in vb]):.1f}" if all(vb) else "same") + " |")
(A / "results/takes_ru_notes_leak.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
