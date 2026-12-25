"""Genre votes per cell and holes. 'vs average' subtracts each name's mean over all takes, since the judge likes some words more than others."""
import json, statistics as st
from collections import Counter, defaultdict
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "results"
g = json.load(open(R / "genre.json")); G = "pop disco bossa funk reggae rock".split()
for arm in "pvh":
    base = {k: st.mean(v[k] for n, v in g.items() if n[0] == arm) for k in next(iter(g.values()))}   # inside one guide type
    for c in G:
        t = [v for k, v in g.items() if k.startswith(f"{arm}_{c}_s")]
        raw = Counter(max(v, key=v.get) for v in t); own = Counter(max(G, key=lambda k: v[k] - base[k]) for v in t)
        print(arm, f"{c:7s}", len(t), "plain", dict(raw), "| vs average", dict(own), "| own", round(st.mean(v[c] for v in t), 3))
d = defaultdict(list)
for l in open(R / "dropouts.txt"):
    n = l.split("/")[1].split("_s")[0]; x = l.split("|")[1].strip(); d[n].append(0 if x == "none" else x.count(";") + 1)
print("holes per take:", dict(d))
