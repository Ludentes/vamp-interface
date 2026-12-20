# Shows: G1 never checks that sidecar line breaks match the lyric line breaks; moving words across lines passes G1 and changes line-based scores.
import sys, json; sys.path.insert(0, ".")
from scripts.music_spec.spec import load_draft, attach_sidecar
from scripts.music_spec.lyrics import load_lyrics
from scripts.music_spec.score_spec import score
p = "data/song_spec/drafts/claude/en_A"
side = json.load(open(p + ".lyrics.json"))
lyr = load_lyrics(side["lyrics"])
base = score(load_draft(p + ".abc"))
# move the last 3 tokens of line 0 to the start of line 1, and first 2 of line 2 to end of line 1
L = [l.split() for l in side["lines"]]
L[1] = L[0][-3:] + L[1] + L[2][:2]; L[0] = L[0][:-3]; L[2] = L[2][2:]
moved = attach_sidecar(load_draft(p + ".abc"), {"lines": [" ".join(x) for x in L]}, lyr)
r = score(moved)
print("lyric line 0:", " ".join(s.text for s in lyr.line_syllables(0)))
print("sidecar line 0 now:", " ".join(L[0]))
print("G1 base:", base["gates"]["G1_lyrics"], " G1 moved:", r["gates"]["G1_lyrics"], " pass:", r["pass"])
print("text base:", base["scores"]["text"], "\ntext moved:", r["scores"]["text"])
print("melody base:", base["scores"]["melody"], "\nmelody moved:", r["scores"]["melody"])
print("all gates moved:", r["gates"])
