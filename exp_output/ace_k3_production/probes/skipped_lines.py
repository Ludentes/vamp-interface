"""Which lines each take skips (GigaAM, harness completeness). Usage: python3 skipped_lines.py > ../results/skipped_lines.md"""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import arms as A
print("| arm | skipped line ids per seed (GigaAM) | lines skipped in >= 2 seeds |\n|---|---|---|")
for arm in A.ARMS:
    per, c = [], Counter()
    for s, lab, a, hj in A.takes(arm):
        L = json.loads(hj.read_text())["dims"]["completeness"]["by_asr"]["gigaam"]["lines"]
        ids = [l["line"] for l in L if l["status"] == "skipped"]
        c.update(ids); per.append(f"s{s}: {ids}")
    print(f"| {arm} | {'; '.join(per)} | {sorted(k for k, v in c.items() if v >= 2)} |")
