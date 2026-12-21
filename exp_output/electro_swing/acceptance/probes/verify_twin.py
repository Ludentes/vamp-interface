"""No-push twin check (CPU): compare the twin build's vocal events (logs/score.json) with the pushed build's.
- pushes remaining: for each push in probes/out/push_landing_<draft>.json (the draft's pushes, via push_landing.py),
  is a vocal word/cont event still starting at the push onset in the twin? (expected 0)
- moved onto the beat: a vocal event of the same pitch now starts at the felt beat and ends where the pushed note ended
- every other difference between the two builds' vocal events, listed (expected: only the word-internal pushes'
  previous notes, held one eighth longer); accompaniment and drum events compared too (expected identical).
Usage: .venv-music/bin/python probes/verify_twin.py DRAFT PUSHED_BUILD TWIN_BUILD -> probes/out/verify_twin_<DRAFT>.json
"""
import json
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1]
draft, pb, tb = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
P = json.loads((pb / "logs/score.json").read_text())
T = json.loads((tb / "logs/score.json").read_text())
pl = json.loads((A / "probes/out" / f"push_landing_{draft}.json").read_text())
moved = json.loads((tb / "logs/nopush.json").read_text())["moved"]
intro = P["form"]["intro_quarters"]
bpm = P["bpm"]
key = lambda e: (round(e["onset_q"], 4), e["kind"], e["pitch"], round(e["dur_q"], 4))
pv, tv = {key(e) for e in P["vocal"]}, {key(e) for e in T["vocal"]}
remaining, on_beat = [], []
for p in pl["pushes"]:
    on, felt = round(p["onset_s"] * bpm / 60 * 4) / 4, round(p["felt_s"] * bpm / 60 * 4) / 4
    if any(abs(e["onset_q"] - on) < 1e-4 and e["kind"] in ("word", "cont") for e in T["vocal"]):
        remaining.append(p["text"])
    src = next(e for e in P["vocal"] if abs(e["onset_q"] - on) < 1e-4 and e["kind"] in ("word", "cont"))
    end = src["onset_q"] + src["dur_q"]
    if any(abs(e["onset_q"] - felt) < 1e-4 and e["pitch"] == src["pitch"] and abs(e["onset_q"] + e["dur_q"] - end) < 1e-4
           for e in T["vocal"]):
        on_beat.append(p["text"])
held = {(round(m["previous_note_held"]["onset_q"] + intro, 4)) for m in moved if m["previous_note_held"]}
pushed_on = {round(p["onset_s"] * bpm / 60 * 4) / 4 for p in pl["pushes"]}
felt_on = {round(p["felt_s"] * bpm / 60 * 4) / 4 for p in pl["pushes"]}
other = [k for k in (pv ^ tv) if k[0] not in pushed_on | felt_on | held]
same_acc = P["accompaniment"] == T["accompaniment"] and P["drums"] == T["drums"]
out = {"draft": draft, "pushes": len(pl["pushes"]), "pushes_remaining": remaining, "moved_onto_beat": len(on_beat),
       "word_internal_previous_held": len(held), "vocal_events_changed": len(pv ^ tv) // 2,
       "other_vocal_differences": sorted(other), "accompaniment_and_drums_identical": same_acc}
(A / "probes/out" / f"verify_twin_{draft}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, ensure_ascii=False))
