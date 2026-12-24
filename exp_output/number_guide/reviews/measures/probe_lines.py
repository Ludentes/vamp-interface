"""The line rule on every stored build (score.json)."""
import sys, json, glob; sys.path.insert(0, ".")
from types import SimpleNamespace as NS
from scripts.music_symbolic import lines as L
print(L.report([], 100))
for p in sorted(glob.glob("exp_output/**/logs/score.json", recursive=True)):
    d = json.load(open(p))
    if not d.get("vocal"): print(p, "no vocal"); continue
    r = L.report([NS(onset=v["onset_q"], dur=v["dur_q"], line=v["line"], kind=v["kind"]) for v in d["vocal"]], d["bpm"]); x = r["lines"]
    print(p.replace("exp_output/", "").replace("/logs/score.json", ""), d["bpm"], len(x), "lines, longest", max(l["seconds"] for l in x), "sparsest", min(l["notes_per_s"] for l in x), "warnings", len(r["warnings"]))
