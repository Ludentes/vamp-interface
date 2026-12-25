"""export._chords: vi that is the ii of the key to come should be "away"; '"ii7".startswith("i")' keeps it "home"."""
import sys; sys.path.insert(0, ".")
from playground.pipeline.variants import lead_spec
from playground.pipeline import export
import re
t = open("playground/pipeline/work/umka-blues/song.lead").read()
lead = ("meter: 4/4\nkey: C\nbpm: 100\nstyle: jazz_standard\nlyrics: data/song_spec/lyrics/umka_jazz.ru.txt\n% a\n"
        "chords: Cmaj7 | Cmaj7 | Am7 | D7\n~:16 ~:16\nkey: G\nchords: Gmaj7 | Gmaj7\n~:16\n")
try:
    s = lead_spec(lead)
    for c in export._chords(s, s): print(c["symbol"], c["roman"], c["function"], c["plain"]["en"], c.get("arrival"))
except Exception as e: print(type(e).__name__, e)
