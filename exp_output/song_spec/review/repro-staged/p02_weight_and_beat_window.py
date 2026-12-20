"""Probe: weight() per meter, and validate_surface's 'within a beat' window (bar/4) vs the real beat length.
A 3/4 line whose skeleton note F4 is sung exactly one beat (2 eighths) after its chord is rejected as
'leaves its skeleton', though the handbook says 'at or within a beat of its chord'."""
from _common import staged, lyric, good, check_all

for m in staged.METERS:
    bar = staged.METERS[m] / 4
    beat = 3.0 if m.endswith("/8") else 8 / int(m.split("/")[1])
    grid = [(x / 2, staged.weight(x / 2, m)) for x in range(int(bar * 2))]
    print(f"{m}: bar={bar} eighths, beat={beat}, surface window bar/4={bar / 4}  {'WRONG' if bar / 4 != beat else 'ok'}")
    print("   weights:", grid)

L = staged.facts(lyric("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"))
a = good()
a["plan"]["meter"] = "3/4"
a["plan"]["lines"] = [{"bars": 3, "group": "A"}, {"bars": 3, "group": "A'"}]
a["harmony"]["lines"] = [{"chords": "C | F | G", "cadence": "HC"}, {"chords": "C | F | G C", "cadence": "PAC"}]
a["skeleton"]["lines"] = [{"notes": "E4 | F4 | D4"}, {"notes": "E4 | F4 | D4 C4"}]
a["rhythm"]["lines"] = [{"rhythm": "~4 2 | 2 _2 2 | 6"}, {"rhythm": "~4 2 | 2 _2 2 | 3 _3"}]
# F4 (skeleton of bar 2) arrives at eighth 8 = one 3/4 beat after the F chord at eighth 6
a["surface"]["lines"] = [{"pitches": "C4 A4 F4 E4 D4"}, {"pitches": "C4 A4 F4 E4 D4 C4"}]
res = check_all(L, a)
print(res)
assert all(not v for s, v in res.items() if s != "surface"), "only surface should fail"
assert any("leaves its skeleton" in x for x in res["surface"]), "expected the beat-window false positive"
print("CONFIRMED: one beat late in 3/4 is rejected (window 1.5 eighths, beat 2)")
