"""Shows listening_pack.approve storing 'yes'/'Y.'/'да' in the y/n columns as False (no validation, unlike the approve column), and a re-rated row with the extra columns left blank keeping no trace of the old answers."""
import csv
import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec import listening_pack as lp

tmp = Path(tempfile.mkdtemp())
lp.PACKS = tmp / "packs"; lp.APPROVALS = tmp / "approvals.json"
(lp.PACKS / "t").mkdir(parents=True)
lp.key_path = lambda name: tmp / f"{name}.key.json"
key = {f"L0{i}": {"draft": f"d{i}.abc", "sha256": "x"} for i in (1, 2, 3)}
lp.key_path("t").write_text(json.dumps(key))
hdr = ["id", "approve (y/n)", "score (1-5)", "ends finished (y/n)", "hum a line after one listen (y/n)",
       "most unfinished line (number or -)", "notes"]
rows = [hdr, ["L01", "y", "4", "yes", "Y.", "3", ""], ["L02", "y", "4", "да", "n", "line 2", ""],
        ["L03", "y", "4", "n", "maybe", "-", ""]]
csv.writer(open(lp.PACKS / "t" / "ratings.csv", "w", newline="")).writerows(rows)
a = lp.approve("t", 3)
for k in ("d1.abc", "d2.abc", "d3.abc"):
    print(k, {f: a[k].get(f) for f in ("ends_finished", "hummable", "most_unfinished_line")})
