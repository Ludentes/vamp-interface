"""Score a filled answer sheet against the key. Per comparison: how many of the 8 trials chose side X (the first arm
named in make_listening.SESSIONS, e.g. CawScar in "CawScar vs A0"; for the duplicate, the lower seed), the one-sided
binomial p for the observed majority, and the verdict at the 7/8 criterion.
Usage: python score_listening.py SESSION ANSWERS.md     (answers.md from the session folder, a/b filled in)"""
import json, math, re, sys
from pathlib import Path
ARCH = Path(__file__).resolve().parents[1]
sess, sheet = sys.argv[1], Path(sys.argv[2])
key = json.loads((ARCH / "results/listen_key.json").read_text())[sess]
ans = {int(m.group(1)): m.group(2).lower() for m in re.finditer(r"\|\s*(\d+)\s*\|\s*([abAB])\s*\|", sheet.read_text())}
res = {}
for i, t in enumerate(key, 1):
    if i not in ans:
        continue
    chosen = t["a"] if ans[i] == "a" else t["b"]
    r = res.setdefault(t["comparison"], {"X": t["X"], "Y": t["Y"], "n": 0, "x": 0})
    r["n"] += 1
    r["x"] += chosen == t["X"]
out = []
for c, r in res.items():
    k = max(r["x"], r["n"] - r["x"])
    p = sum(math.comb(r["n"], j) for j in range(k, r["n"] + 1)) / 2 ** r["n"]
    verdict = ("X less synthetic" if r["x"] >= 7 else "Y less synthetic" if r["n"] - r["x"] >= 7 else "no call") \
        if r["n"] == 8 else "incomplete"
    out.append(f"| {c} | {r['X']} vs {r['Y']} | {r['x']}/{r['n']} chose X | p={p:.3f} | {verdict} |")
txt = "| comparison | X vs Y (example trial) | count | one-sided p | verdict at 7/8 |\n|---|---|---|---|---|\n" + "\n".join(out)
(ARCH / f"results/listening_session{sess}.md").write_text(txt + "\n")
print(txt)
