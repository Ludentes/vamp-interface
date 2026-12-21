"""Pre-flight probe q5 (F14): the Task 20 test numbers computed by hand-rule in code, on today's 4/4 weights
(Spec.metric_weight: 0 -> 1, 2 -> 0.75, 1 and 3 -> 0.5, eighths 0.25, else 0.125). Two measures:
LHL = Longuet-Higgins & Lee as the plan defines it (a note held across a stronger position: the strongest grid
position strictly inside (onset, onset + dur), size = weight(crossed) - weight(onset));
TODAY = score_spec.rhythm_scores' rule (onset weight <= 0.25 and onset + dur past the next beat).
Pure Python; no music21. Run: .venv-music/bin/python -I <this file>"""
import json, pathlib
from fractions import Fraction as F
BAR = F(4)
def w(pos):
    pos = pos % BAR
    if pos == 0: return 1.0
    if pos == 2: return 0.75
    if pos.denominator == 1: return 0.5
    if (pos * 2).denominator == 1: return 0.25
    return 0.125
GRID = F(1, 12)
def lhl(notes):
    out = []
    for on, dur in notes:
        k, best = on + GRID, None
        while k < on + dur:
            if best is None or w(k) > w(best): best = k
            k += GRID
        if best is not None and w(best) > w(on):
            out.append({"onset": str(on), "crossed": str(best), "size": w(best) - w(on)})
    return out
def today(notes):
    n = 0
    for on, dur in notes:
        nxt = (on // 1 + 1)  # 4/4: beat = 1 quarter
        n += w(on) <= 0.25 and on + dur > nxt
    return n
cases = {
    "tresillo_bar (3,3,2 eighths)": [(F(0), F(3, 2)), (F(3, 2), F(3, 2)), (F(3), F(1))],
    "push (7/2, 1) onto the next downbeat": [(F(7, 2), F(1))],
    "held offbeat (1/2, 1)": [(F(1, 2), F(1))],
    "rest-broken offbeats": [(F(1, 2), F(1, 2)), (F(3, 2), F(1, 2))],
    "beat 2 held over mid-bar (1, 2)": [(F(1), F(2))],
}
out = {}
for name, notes in cases.items():
    out[name] = {"LHL": lhl(notes), "LHL_count": len(lhl(notes)), "TODAY_count": today(notes)}
    print(name, out[name])
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
