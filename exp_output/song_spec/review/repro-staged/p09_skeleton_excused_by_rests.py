"""Probe: validate_surface excuses a skeleton note whenever a rest sounds at its chord onset
(`sounding(ct) is not None` guard), so a melody that rests on every chord onset never has to sing its
skeleton, except the final note."""
from _common import staged, lyric, good, check_all

L = staged.facts(lyric("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"))
a = good()
a["harmony"]["lines"] = [{"chords": "C | F | G", "cadence": "HC"}, {"chords": "C | F | G C", "cadence": "PAC"}]
a["plan"]["lines"] = [{"bars": 3, "group": "A"}, {"bars": 3, "group": "A'"}]
a["skeleton"]["lines"] = [{"notes": "E4 | F4 | D4"}, {"notes": "E4 | F4 | D4 C4"}]
# rest at every chord onset except the cadence; syllables sung off the chord onsets
a["rhythm"]["lines"] = [{"rhythm": "~2 2 4 | ~4 4 | 6 ~2"}, {"rhythm": "~2 2 4 | ~4 4 | 4 _2 ~2"}]
# skeleton E4 (bar 1) and F4 (bar 2) never sung at or near their chord onsets (rests there)
a["surface"]["lines"] = [{"pitches": "G4 G4 F4 D4"}, {"pitches": "G4 G4 F4 D4 C4"}]
res = check_all(L, a)
print(res)
assert all(not v for v in res.values())
print("CONFIRMED: skeleton notes 1-2 of both lines never sung near their chords, yet every stage passes")
