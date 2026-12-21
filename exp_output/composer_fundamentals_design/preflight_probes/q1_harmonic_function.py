"""Pre-flight probe q1 (F1): what music21 10.5.2's analysis.harmonicFunction.romanToFunction returns for the
diatonic (and a few chromatic) Roman numerals in C major and C minor. Decides which T/S/D the plan can take from
music21 and which need a named exception.
Run: .venv-music/bin/python -I exp_output/composer_fundamentals_design/preflight_probes/q1_harmonic_function.py"""
import json, pathlib, music21
from music21 import roman
from music21.analysis import harmonicFunction as HF
out = {"music21": music21.VERSION_STR}
for key, figs in [("C", ["I", "ii", "iii", "IV", "V", "V7", "vi", "viio", "viio7", "viiø7", "bVI", "bVII", "iv", "bIII"]),
                  ("c", ["i", "iio", "III", "iv", "v", "V", "V7", "VI", "VII", "viio", "viio7", "bII", "IV"])]:
    row = {}
    for f in figs:
        try:
            rn = roman.RomanNumeral(f, key)
            fn = HF.romanToFunction(rn)
            row[f] = None if fn is None else str(fn.value if hasattr(fn, "value") else fn)
        except Exception as e:  # noqa: BLE001
            row[f] = f"ERROR {type(e).__name__}: {e}"
    out[key] = row
    print(key, row)
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
