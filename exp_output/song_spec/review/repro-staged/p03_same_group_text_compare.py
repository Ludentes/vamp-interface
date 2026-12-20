"""Probe: 'same rhythm' / 'same pitches' for lines of one melody compare raw text, so an optional '|',
'2' vs '2.0', or an enharmonic spelling makes identical music a violation."""
from _common import staged, lyric, good

L = staged.facts(lyric("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"))
a = good()
a["plan"]["lines"][1]["group"] = "A"          # exact repeat (same chords, skeleton, rhythm, pitches)
a["harmony"]["lines"][0] = {"chords": "C F | G C", "cadence": "IAC"}
a["harmony"]["lines"][1] = {"chords": "C F | G C", "cadence": "PAC"}
# not needed for the rhythm/surface stage checks; harmony would complain about no open line, ignore it
a["skeleton"]["lines"] = [{"notes": "E4 F4 | D4 C4"}, {"notes": "E4 F4 | D4 C4"}]
a["rhythm"]["lines"] = [{"rhythm": "~2 2 2 2 | 4 _2 ~2"}, {"rhythm": "~2 2 2 2 4 _2 ~2"}]   # '|' is "optional"
print("rhythm, '|' omitted in one line:", staged.validate_rhythm(L, a))
a["rhythm"]["lines"][1]["rhythm"] = "~2 2 2 2.0 | 4 _2 ~2"
print("rhythm, 2 vs 2.0:", staged.validate_rhythm(L, a))
a["rhythm"]["lines"][1]["rhythm"] = "~2 2 2 2 | 4 _2 ~2"
a["surface"]["lines"] = [{"pitches": "C4 F4 E4 D4 C4"}, {"pitches": "C4 F4 E4 | D4 C4"}]
print("surface, '|' in one line:", staged.validate_surface(L, a))
a["surface"]["lines"] = [{"pitches": "C4 F4 E4 D4 C4"}, {"pitches": "C4 E#4 E4 D4 C4"}]
print("surface, E#4 == F4:", staged.validate_surface(L, a))
