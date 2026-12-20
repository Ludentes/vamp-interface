"""Probe: the brief numbers lyric lines 0-based ('LYRIC LINES (0-based)', 'line 0 ...', similar pairs like
(0, 1), climax_line 0-based) while every violation fed back for repair says 1-based 'line 1', 'lines 1 and 2'.
A repair prompt therefore points at the wrong line under the brief's own numbering."""
from _common import staged, lyric, good
from scripts.music_spec import staged_run

L = staged.facts(lyric("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"))
a = good()
a["harmony"]["lines"][0]["chords"] = "C F | C"
v = staged.validate_harmony(L, a)
p = staged_run.prompt("harmony", L, {"plan": a["plan"]}, "en", "", ("...", v))
print([x for x in p.splitlines() if x.startswith("line ") or x.startswith("LYRIC") or x.startswith("Lines with")])
print("violation fed back:", v)
