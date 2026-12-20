# Shows: the design asks for the corruption calibration on every draft, the tests run it on Silent Night only; this runs it on all passing drafts.
import sys, glob; sys.path.insert(0, ".")
from scripts.music_spec import corrupt
from scripts.music_spec.spec import load_draft
from scripts.music_spec.score_spec import score
checks = [("displace", lambda s: corrupt.displace(s), [("text", "stress_fit")]),
          ("perturb", lambda s: corrupt.perturb_pitches(s, 0), [("melody", "conjunct"), ("harmony", "chord_tone_fit")]),
          ("rotate", corrupt.rotate_chords, [("harmony", "chord_tone_fit"), ("harmony", "cadence")]),
          ("flatten", corrupt.flatten_rhythm, [("means", "rhythm")]),
          ("repeat", corrupt.repeat_first_phrase, [("melody", "literal_repeat"), ("melody", "development")])]
fails = 0
for p in sorted(glob.glob("data/song_spec/drafts/*/*.abc")):
    s = load_draft(p); r = score(s)
    if not r["pass"]: continue
    for name, f, targets in checks:
        c = score(f(s))
        for g, m in targets:
            a = r["means"][m] if g == "means" else r["scores"][g][m]
            b = c["means"][m] if g == "means" else c["scores"][g][m]
            if not b < a:
                fails += 1
                print(f"{p.split('drafts/')[1]:16s} {name:8s} {g}.{m}: {a} -> {b} (did not drop)")
print("non-dropping cases:", fails)
