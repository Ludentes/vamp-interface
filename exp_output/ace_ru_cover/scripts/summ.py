"""Print the key harness numbers for every JSON in the given dirs (or files). Usage: python summ.py DIR|FILE ..."""
import json, sys
from pathlib import Path
fs = []
for a in sys.argv[1:]:
    p = Path(a)
    fs += sorted(p.glob("*.json")) if p.is_dir() else [p]
print("| label | recall | kappa | pacc50 | chroma | vrecall | onsetF1 | transp | skipped | garbled | f0 med | failed |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for f in fs:
    d = json.loads(f.read_text())
    if "dims" not in d:
        continue
    m, D = d["dims"].get("melody", {}), d["dims"]
    c = D.get("completeness", {})
    print(f"| {d.get('label', f.stem)} | {D['intelligibility'].get('word_recall')} | {m.get('dtw_kappa', '-')} | "
          f"{m.get('pitch_acc_50c', '-')} | {m.get('chroma_acc_50c', '-')} | {m.get('voicing_recall', '-')} | "
          f"{m.get('onset_f1_100ms', '-')} | {m.get('transpose_st', '-')} | {c.get('skipped_lines')} | "
          f"{c.get('garbled_lines')} | {D['register'].get('f0_median_midi')} | {','.join(d['gates']['failed'])} |")
