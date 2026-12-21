"""Score the filled mp3_k3_ab/answers.md against the key. Usage: python3 score_listening.py [ANSWERS.md]
-> results/listening.md: per question, trials won by K=3 (all 8 and per song); pass at >= 7 of 8 for either side."""
import json, re, sys
from pathlib import Path
ARCH = Path(__file__).resolve().parents[1]
REPO = ARCH.parents[1]
ans = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "exp_output/music_symbolic/finals/mp3_k3_ab/answers.md"
key = json.loads((ARCH / "results/listen_key.json").read_text())
rows = {}
for ln in ans.read_text().splitlines():
    m = re.match(r"\|\s*(\d+)\s*\|\s*([ab])?\s*\|\s*([ab])?\s*\|\s*([ab])?\s*\|", ln.strip())
    if m:
        rows[int(m.group(1))] = (m.group(2), m.group(3), m.group(4))
out = ["# Listening result: K=3 vs K=2 (mp3_k3_ab)", ""]
for qi, q in enumerate(("Q1 keep", "Q2 voice less synthetic", "Q3 piano more natural")):
    won, n, per = 0, 0, {"RU": [0, 0], "EN": [0, 0]}
    for i, t in enumerate(key["trials"], 1):
        c = rows.get(i, (None, None, None))[qi]
        if c:
            n += 1; per[t["song"]][1] += 1
            if t[c] == t["K3"]:
                won += 1; per[t["song"]][0] += 1
    verdict = "K=3" if won >= 7 else ("K=2" if n - won >= 7 else "no call")
    out.append(f"- {q}: K=3 {won} / {n} answered (RU {per['RU'][0]}/{per['RU'][1]}, EN {per['EN'][0]}/{per['EN'][1]})"
               f" -> {verdict}")
(ARCH / "results/listening.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
