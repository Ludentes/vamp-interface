"""Probe: a melisma slot right after a rest. validate_rhythm only rejects '_' as the very first token, so
'~2 _2 ...' (line opens with rest then melisma) and 'low 4 ~2 _2' (rest inside a syllable) pass. assemble()
then writes a lead whose line starts with '_', and the scorer's syllable_tokens() glues that melisma onto the
previous line's last syllable."""
from _common import staged, lyric, good, check_all
from scripts.music_spec.compose import build
from scripts.music_spec.spec import attach_sidecar, from_abc, syllable_tokens
from scripts.music_spec.lyrics import load_lyrics

lyr = lyric("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n")
L = staged.facts(lyr)
a = good()
# line 2: rest, then a melisma slot with no syllable before it on this line
a["rhythm"]["lines"][1]["rhythm"] = "~1 _1 2 2 2 | 4 _2 ~2"
a["surface"]["lines"][1]["pitches"] = "D4 C4 F4 E4 D4 C4"
print("rhythm (line opens rest + melisma):", staged.validate_rhythm(L, a))
print("surface:", staged.validate_surface(L, a))
lead = staged.assemble(L, a, str(lyr))
print(lead)
abc, side = build(lead)
print("sidecar lines:", side["lines"])
s = attach_sidecar(from_abc(abc), side, load_lyrics(lyr))
print("syllables as the scorer groups them:", [(t, len(ns)) for t, _, ns in syllable_tokens(s)])

b = good()
# line 1: 'low' sung, a rest, then a melisma of 'low': a rest inside one syllable
b["rhythm"]["lines"][0]["rhythm"] = "~2 2 2 2 | 3 ~1 _2 ~2"
b["surface"]["lines"][0]["pitches"] = "C4 F4 E4 D4 D4"
print("rest inside a syllable, rhythm:", staged.validate_rhythm(L, b))
