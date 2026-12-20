"""Probe: a primed variant (A') is meant to keep the start of A and change only the end. Harmony and skeleton
enforce that, but rhythm and surface compare only lines with the identical group letter, so A' may have a
completely different rhythm and tune over the shared chords: the 'period' the plan promised is not checked
where it is heard. Also: for exact repeats with a different syllable count (allowed up to 3), nothing at all is
shared below the skeleton."""
from _common import staged, lyric, good, check_all

L = staged.facts(lyric("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"))
a = good()
# line 2 (A'): different rhythm (anacrusis of 3 instead of 2, dotted figure) and a different contour
a["rhythm"]["lines"][1]["rhythm"] = "~3 1 3 1 | 4 _2 ~2"
a["surface"]["lines"][1]["pitches"] = "G4 A4 G4 D4 C4"
res = check_all(L, a)
print(res)
assert all(not v for v in res.values())
print("CONFIRMED: A' with a different rhythm and tune from the first note passes every stage")
