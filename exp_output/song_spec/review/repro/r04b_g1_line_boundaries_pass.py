# Shows: a sidecar whose line breaks disagree with the lyric file passes ALL gates (G1 included) and its line-based scores change.
import sys, json; sys.path.insert(0, ".")
from scripts.music_spec.spec import load_draft, attach_sidecar
from scripts.music_spec.lyrics import load_lyrics
from scripts.music_spec.score_spec import score
for p in ["data/song_spec/drafts/claude/en_A", "data/song_spec/drafts/yue2/en_s5"]:
    side = json.load(open(p + ".lyrics.json")); lyr = load_lyrics(side["lyrics"])
    base = score(load_draft(p + ".abc"))
    for k in (1, 2, 3):
        L = [l.split() for l in side["lines"]]
        L[1] = L[0][-k:] + L[1]; L[0] = L[0][:-k]
        r = score(attach_sidecar(load_draft(p + ".abc"), {"lines": [" ".join(x) for x in L]}, lyr))
        print(p.split('/')[-1], f"move {k} tokens line0->line1: pass={r['pass']} G1={r['gates']['G1_lyrics']}",
              "line_ends", base["scores"]["text"]["line_ends"], "->", r["scores"]["text"]["line_ends"],
              "| text mean", base["means"]["text"], "->", r["means"]["text"])
