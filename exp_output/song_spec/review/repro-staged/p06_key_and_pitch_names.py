"""Probe: key_of() accepts any string whose first letter is A-G (pitch_class ignores other characters), so
'A minor', 'Ebmin', 'C dorian' pass validate_plan and are read as MAJOR keys. midi() loses the octave carry for
Cb and B# (Cb4 should be 59, B#3 should be 60). FLAT_KEYS misses Abm/Cb."""
from _common import staged, lyric, good

L = staged.facts(lyric("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"))
for k in ["A minor", "Ebmin", "C dorian", "Gx", "Am", "Ebm", "F#m"]:
    a = good()
    a["plan"]["key"] = k
    try:
        ko = staged.key_of(a["plan"])
    except Exception as e:
        ko = repr(e)
    print(f"key {k!r}: plan violations={staged.validate_plan(L, a)}  key_of -> {ko}")
for n, want in [("Cb4", 59), ("B#3", 60), ("Fb4", 64), ("E#4", 65), ("C4", 60)]:
    print(f"midi({n}) = {staged.midi(n)}  expected {want}  {'WRONG' if staged.midi(n) != want else 'ok'}")
print("pitch_name(68, 'Abm') =", staged.pitch_name(68, "Abm"), "(sharps in a flat key)")
# Consequence in Gb major: the 4th degree Cb5 is read an octave too high -> leap and range violations
a = good()
print("Gb major line 'Db5 Cb5 Bb4' intervals:",
      [staged.midi(y) - staged.midi(x) for x, y in zip(["Db5", "Cb5"], ["Cb5", "Bb4"])], "(should be -2, -1)")
