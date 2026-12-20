"""Probe: the leading-tone rule fires on every scale-degree-7 note whatever the chord, so a plain G-B-G
figure over the G chord (B is a chord tone of V, the line stays on V for a half cadence) is rejected; the
handbook's rule is about V(7) -> I resolution."""
from _common import staged, lyric, good, check_all

L = staged.facts(lyric("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"))
a = good()
a["plan"]["climax_line"] = 0
a["harmony"]["lines"] = [{"chords": "C | G", "cadence": "HC"}, {"chords": "C | G C", "cadence": "PAC"}]
a["skeleton"]["lines"] = [{"notes": "E4 | G4"}, {"notes": "E4 | D4 C4"}]
a["rhythm"]["lines"] = [{"rhythm": "~2 2 2 2 | 2 _2 _2 ~2"}, {"rhythm": "~2 2 2 2 | 4 _2 ~2"}]
a["surface"]["lines"] = [{"pitches": "E4 G4 E4 G4 B4 G4"}, {"pitches": "C4 F4 E4 D4 C4"}]
res = check_all(L, a)
print(res)
assert all(not v for s, v in res.items() if s != "surface")
assert res["surface"] and all("leading tone" in x for x in res["surface"])
print("CONFIRMED: G-B-G over a G chord (half cadence) rejected by the leading-tone rule")
