"""What both recognisers wrote for each take, and where the holes are. Usage: heard.py CELL [END_S]"""
import glob, json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
for f in sorted(glob.glob(f"{R}/results/harness/{sys.argv[1]}_s*.json")):
    r = json.load(open(f)); a = r["dims"]["intelligibility"]["asr"]
    for k in a: print(Path(f).stem, f"{k:8s}", f"{a[k]['word_recall_sound']:.2f}", a[k]["hyp"])
