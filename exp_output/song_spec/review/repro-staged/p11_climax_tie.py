"""Probe: the climax checks use strict '>' over lines in order, so when an earlier line (of another melody)
reaches the same top note as the climax line, the earlier line 'holds the highest note' and the draft fails.
Reaching the same peak again in the climactic phrase is ordinary; the check demands a strictly unique peak."""
from _common import staged, lyric, good, check_all

L = staged.facts(lyric("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\nD+ay has c+ome at l+ast.\n",
                       "three.en.txt"))
a = good()
a["plan"] = {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 2,
             "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}, {"bars": 2, "group": "B"}]}
a["harmony"]["lines"].append({"chords": "C F | G C", "cadence": "PAC"})
a["skeleton"]["lines"].append({"notes": "E4 F4 | D4 C4"})   # same peak F4 as line 1
res = check_all(L, a, ["plan", "harmony", "skeleton"])
print(res)
assert any("highest skeleton note is in line 1" in x for x in res["skeleton"])
print("CONFIRMED: a tie for the top note with an earlier line fails the climax check")
