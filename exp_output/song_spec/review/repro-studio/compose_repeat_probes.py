"""Probes for compose.parse_lead `repeat:` handling."""
import sys, traceback
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_spec.compose import build
from scripts.music_spec.spec import from_abc

HEAD = "meter: 4/4\nkey: C\nbpm: 60\nlyrics: x.txt\n"

def run(name, body):
    print(f"--- {name}")
    try:
        abc, side = build(HEAD + body)
        s = from_abc(abc)
        print("lines:", side["lines"])
        print("chords:", [(c.time, c.symbol) for c in s.chords])
        print("notes:", [(n.onset, n.pitch) for n in s.notes])
        print("sections:", s.sections)
    except Exception as e:
        print("RAISES", repr(e))

# A: chorus ends mid-bar (a pickup into the bridge belongs to "% bridge"); repeat copies a partial bar
run("A: repeated section ends mid-bar (pickup into next section)", """% verse
chords: C | G
a:E4:8 b:F4:6
% chorus
chords: Am | F
c:A4:2 d:G4:8 e:E4:6
% bridge
chords: Dm | G
f:D4:8 g:G4:8
repeat: chorus
% outro
chords: C | C
h:C4:16
""")

# B: unknown section name
run("B: repeat of a section that does not exist", """% verse
chords: C | G
a:E4:16
repeat: chrous
""")

# C: section whose chords line has fewer bars than its notes (borrowed by the next section)
run("C: chord count != bar count inside the repeated section", """% verse
chords: C
a:E4:16
% chorus
chords: Am | F | G
c:A4:16
repeat: verse
""")

# D: repeat before any header meter
run("D: repeat placed where meter header is missing", """% verse
a:E4:8
repeat: verse
""")

# E: repeat of a section with a melisma and a line spanning the section boundary
run("E: lyric line spans the section boundary", """% verse
chords: C | G
a:E4:8 b:F4:8
% chorus
chords: Am | F
c:A4:8 d:G4:8
repeat: chorus
""")

# A2: chorus starts on a barline but ends with a pickup into the bridge (bridge mark mid-bar).
# The guard checks the chorus start and the current end, never the chorus end (e1).
run("A2: repeated section ends mid-bar, current position on a barline", """% verse
chords: C | G
a:E4:8 b:F4:8
% chorus
chords: Am | F | C
c:A4:8 d:G4:8 e:E4:2
% bridge
chords: Dm | G
f:D4:6 g:G4:8
repeat: chorus
% outro
chords: C | C
h:C4:8 i:C4:8
""")
