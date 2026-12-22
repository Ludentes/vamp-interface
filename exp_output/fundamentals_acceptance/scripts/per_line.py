"""Per-line coverage (GigaAM, then Whisper) of the given takes, from the harness JSONs.
Usage: python per_line.py SONG LABEL ...  -> markdown on stdout"""
import json, sys
from pathlib import Path
F = Path(__file__).resolve().parents[1]
song = sys.argv[1]
for lab in sys.argv[2:]:
    d = json.load(open(F / song / "cover/results/harness" / f"{lab}.json"))
    c = d["dims"]["completeness"]["by_asr"]
    print(f"\n#### {lab}\n\n| line | text | GigaAM coverage | status | Whisper coverage | status |\n|---|---|---|---|---|---|")
    g, w = c["gigaam"]["lines"], c.get("whisper", {}).get("lines", [])
    for i, l in enumerate(g):
        ww = w[i] if i < len(w) else {"coverage": "", "status": ""}
        print(f"| {l['line']+1} | {l['text']} | {l['coverage']} | {l['status']} | {ww['coverage']} | {ww['status']} |")
