"""Own-genre score of each English take against the average of that name over the 24 takes, as summary.py of the genre scan does."""
import json, statistics as st
from pathlib import Path
j = json.loads((Path(__file__).resolve().parents[1] / "results/genre_en.json").read_text()); G = ("rock", "pop", "bossa")
base = {k: st.mean(v[k] for v in j.values()) for k in G}
for s in range(1, 9):
    print(s, {g: (max(G, key=lambda k: j[f"en_{g}_s{s}"][k] - base[k]), round(j[f"en_{g}_s{s}"][g] - base[g], 3)) for g in G})
