"""How much melody two staged drafts share: lines with identical rhythm, identical pitches, and same harmony.
Usage: .venv-music/bin/python exp_output/electro_swing/acceptance/scripts/shared_melody.py RUN_A RUN_B"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_spec import staged  # noqa: E402

S = REPO / "exp_output/electro_swing/acceptance/staged"
a, b = (json.loads((S / n / "artifacts.json").read_text(encoding="utf-8")) for n in sys.argv[1:3])
ra, rb = a["rhythm"]["lines"], b["rhythm"]["lines"]
pa, pb = a["surface"]["lines"], b["surface"]["lines"]
same_r = sum(staged.parse_rhythm(x["rhythm"]) == staged.parse_rhythm(y["rhythm"]) for x, y in zip(ra, rb))
same_p = sum(x["pitches"].split() == y["pitches"].split() for x, y in zip(pa, pb))
print(f"{sys.argv[1]} vs {sys.argv[2]}: same rhythm {same_r}/{len(ra)} lines, same pitches {same_p}/{len(pa)} lines, "
      f"same harmony {a['harmony'] == b['harmony']}, same plan {a['plan'] == b['plan']}")
