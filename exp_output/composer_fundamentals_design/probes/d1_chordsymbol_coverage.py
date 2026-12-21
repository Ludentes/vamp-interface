"""Design probe d1: can music21 ChordSymbol replace spec.quality_intervals for every quality and alias we accept?
Compares pitch-class sets (root C) of our parser with music21's, for symbols as written and with b->- root spelling.
Run: .venv-music/bin/python -I exp_output/composer_fundamentals_design/probes/d1_chordsymbol_coverage.py
Writes d1_chordsymbol_coverage.json next to this file."""
import json, pathlib, sys
REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_spec import spec as S
from music21 import harmony
out = {"same": [], "differ": [], "error": [], "flat_root": {}}
quals = sorted(set(S.QUALITY_INTERVALS) | set(S.QUALITY_ALIASES)) + ["7b9", "7#9", "7#11", "13b9", "7(b9,#11)", "maj7(#11)", "7b13", "7#9#11"]
for q in quals:
    sym = "C" + q
    try:
        ours = sorted(S.parse_chord(0.0, sym).pcs)
    except Exception as e:
        ours = f"ours ERROR {e}"
    try:
        cs = harmony.ChordSymbol(sym)
        theirs = sorted({p.pitchClass for p in cs.pitches})
    except Exception as e:
        out["error"].append({"sym": sym, "ours": ours, "m21": f"{type(e).__name__}: {e}"}); continue
    (out["same"] if ours == theirs else out["differ"]).append({"sym": sym, "ours": ours, "m21": theirs})
for sym in ["Bb7", "B-7", "Ebm7", "E-m7", "Abmaj7", "A-maj7", "Db7", "D-7", "F#m7b5", "Bb/D", "B-/D", "C/E"]:
    try:
        cs = harmony.ChordSymbol(sym)
        out["flat_root"][sym] = {"root": cs.root().name, "bass": cs.bass().name, "pcs": sorted({p.pitchClass for p in cs.pitches})}
    except Exception as e:
        out["flat_root"][sym] = f"{type(e).__name__}: {e}"
print(f"same {len(out['same'])} differ {len(out['differ'])} error {len(out['error'])}")
for d in out["differ"]: print("DIFF", d)
for d in out["error"]: print("ERR ", d)
for k, v in out["flat_root"].items(): print("ROOT", k, v)
(pathlib.Path(__file__).with_suffix(".json")).write_text(json.dumps(out, indent=1))
