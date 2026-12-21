"""Design probe d2: where do music21 TimeSignature weights differ from our two weight functions?
For each meter we allow, at every sixteenth of the bar: Spec.metric_weight (quarters), styles.weight (eighths) and
music21 getAccentWeight / beatStrength-style depth (default and explicit groupings). Lists the differing positions,
which is the size of the score change the meter slice must report.
Note: the "m21_accent" column (TimeSignature.getAccentWeight without forcePositionMatch) snaps offsets and is not
used by the design; the "beatStrength" table at the end (notes in a Measure) is the music21 measure the spec cites.
Run: .venv-music/bin/python -I exp_output/composer_fundamentals_design/probes/d2_meter_weights.py"""
import json, pathlib, sys
from fractions import Fraction as F
REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_spec import spec as S, styles as ST
from music21 import meter
out = {}
def m21_weights(ts_text, bar_q):
    ts = meter.TimeSignature(ts_text)
    # accent hierarchy down to the sixteenth: depth-based weights, as music21's own getAccentWeight
    ts.accentSequence.partition(ts.beatSequence.partitionDisplay if False else ts.beatSequence) if False else None
    res = {}
    for k in range(int(bar_q * 4)):
        q = F(k, 4)
        res[str(q)] = round(float(ts.getAccentWeight(float(q), forcePositionMatch=True, permitMeterModulus=True)), 4) if True else None
    return res
for ts_text, num, den in [("2/4", 2, 4), ("3/4", 3, 4), ("4/4", 4, 4), ("6/8", 6, 8), ("12/8", 12, 8), ("3+2/4", 5, 4), ("2+2+3/8", 7, 8)]:
    bar_q = num * 4 / den
    spec = S.Spec("x", 100, "C", [(0.0, bar_q, (num, den))], [], [])
    row = {}
    m21ts = meter.TimeSignature(ts_text)
    for k in range(int(bar_q * 4)):
        q = k / 4
        ours_q = spec.metric_weight(q)
        meter_key = f"{num}/{den}"
        ours_e = ST.weight(q * 2, meter_key) if meter_key in ST.METERS else None
        try:
            bs = float(m21ts.getBeatProportionStr(q)) if False else None
        except Exception:
            bs = None
        acc = m21ts.getAccentWeight(q, forcePositionMatch=False)
        row[f"{q:g}"] = {"spec": ours_q, "styles": ours_e, "m21_accent": round(float(acc), 4)}
    out[ts_text] = row
    diff = [p for p, r in row.items() if r["styles"] is not None and abs(r["spec"] - r["styles"]) > 1e-9]
    print(ts_text, "spec!=styles at", diff)
    print("   m21 accent:", {p: r["m21_accent"] for p, r in row.items()})
    print("   spec      :", {p: r["spec"] for p, r in row.items()})
# beatStrength of notes on a grid in a stream (what note.beatStrength gives)
from music21 import stream, note
bs = {}
for ts_text in ["2/4", "3/4", "4/4", "6/8", "12/8", "3+2/4", "2+2+3/8"]:
    ts = meter.TimeSignature(ts_text); m = stream.Measure(); m.append(ts)
    n_q = ts.barDuration.quarterLength
    for k in range(int(n_q * 4)):
        m.append(note.Note("C4", quarterLength=0.25))
    bs[ts_text] = {f"{n.offset:g}": round(n.beatStrength, 4) for n in m.notes}
    print(ts_text, "beatStrength:", bs[ts_text])
out["beatStrength"] = bs
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
