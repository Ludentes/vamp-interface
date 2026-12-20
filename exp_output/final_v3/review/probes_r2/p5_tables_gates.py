"""Probe p5: tables.py ranking inputs on the real harness JSONs (read-only).
(a) plain takes are scored without a score MIDI, so they never carry the melody_shape gate, while cover takes do;
    tables ranks both in one per-song list with "quality pass" first.
(b) failed_quality includes provisional-tier checks (trailing_silence, start_level, clicks...): how many takes fail
    quality on provisional checks only.
(c) takes with no harness JSON (error / not yet scored) silently vanish from cells' n.
Run: python3 -I p5_tables_gates.py
"""
import collections
import json
from pathlib import Path

A = Path(__file__).resolve().parents[2]
st = collections.defaultdict(lambda: collections.Counter())
for j in sorted((A / "results/harness").glob("*.json")):
    if not (A / "takes" / j.name).exists():
        continue
    d = json.loads(j.read_text())
    mode = "cover" if "_cover_" in j.stem else "plain"
    ch = d["gates"]["checks"]
    fq = d["gates"]["failed_quality"]
    st[mode]["n"] += 1
    st[mode]["has_melody_gate"] += "melody_shape" in ch
    st[mode]["quality_pass"] += not fq
    st[mode]["fail_melody_only"] += fq == ["melody_shape"]
    prov = [k for k in fq if ch[k]["tier"] == "provisional"]
    st[mode]["fail_provisional_only"] += bool(fq) and len(prov) == len(fq)
for m, c in st.items():
    print(m, dict(c))
takes = {p.stem for p in (A / "takes").glob("*.json")}
scored = {p.stem for p in (A / "results/harness").glob("*.json")}
print("takes without a harness JSON (absent from tables):", len(takes - scored))
