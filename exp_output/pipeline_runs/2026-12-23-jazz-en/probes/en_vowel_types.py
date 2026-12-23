"""Does Awata's pitch model type any English vowel as a consonant (the RU x/y bug, guide_pitch_ru)? Compares every dsdict."""
import re, sys
from pathlib import Path
A = Path(sys.argv[1]); T = {}
for f in sorted(A.rglob("dsdict*.yaml")):
    t = dict(re.findall(r"-\s*\{symbol:\s*(en/[^,\s]+),\s*type:\s*(\w+)\}", f.read_text(encoding="utf-8")))
    if t: T[str(f.relative_to(A))] = t
syms = sorted(set().union(*T.values()))
print(len(T), "dictionaries with en/ symbols;", len(syms), "symbols")
for s in syms:
    v = {k: d.get(s) for k, d in T.items()}
    if len(set(v.values())) > 1: print(s, v)
print("vowels in dspitch:", [s for s, k in next((d for f, d in T.items() if "dspitch" in f), {}).items() if k == "vowel"])
