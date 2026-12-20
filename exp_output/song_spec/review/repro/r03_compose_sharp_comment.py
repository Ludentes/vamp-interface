# Shows: compose.parse_lead strips everything after '#' as a comment, so sharp keys (F#m) silently become F and sharp pitches (F#4) crash.
import sys; sys.path.insert(0, ".")
from scripts.music_spec.compose import build, parse_lead
silent = """meter: 4/4
key: F#m
bpm: 60
lyrics: x.txt
% verse
chords: A
a:A4:4 b:B4:4
"""
abc, side = build(silent)
print("key line in ABC:", [l for l in abc.splitlines() if l.startswith("K:")])  # expect K:F#m, get K:F
crash = silent.replace("a:A4:4", "a:F#4:4")
try:
    build(crash)
except Exception as e:
    print("sharp pitch ->", type(e).__name__, e)
