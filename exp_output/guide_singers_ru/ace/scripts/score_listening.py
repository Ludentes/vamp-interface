"""Score the filled answers.md against the key. Usage: python score_listening.py [ANSWERS.md]
-> results/listening.md (Q1 and Q2: trials won by Oktyabrina B, pass at >= 7 of 8 for either side)."""
import json, re, sys
from pathlib import Path
ARCH = Path(__file__).resolve().parents[1]
REPO = ARCH.parents[2]
ans = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "exp_output/music_symbolic/finals/mp3_guide_singers_ru/answers.md"
key = json.loads((ARCH / "results/listen_key.json").read_text())
rows = {}
for ln in ans.read_text().splitlines():
    m = re.match(r"\|\s*(\d+)\s*\|\s*([ab])?\s*\|\s*([ab])?\s*\|", ln.strip())
    if m:
        rows[int(m.group(1))] = (m.group(2), m.group(3))
out = ["# Listening result: Oktyabrina B vs Awata", ""]
for qi, q in enumerate(("Q1 less synthetic", "Q2 keep")):
    won = n = 0
    for i, t in enumerate(key["trials"], 1):
        c = rows.get(i, (None, None))[qi]
        if c:
            n += 1
            won += t[c] == t["X"]
    verdict = "Oktyabrina B" if won >= 7 else ("Awata" if n - won >= 7 else "no call")
    out.append(f"- {q}: Oktyabrina B {won} / {n} answered -> {verdict}")
(ARCH / "results/listening.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
