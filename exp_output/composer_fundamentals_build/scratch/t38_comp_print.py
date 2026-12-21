"""Print the comp voicings of the test fixtures (Task 38 eyeball check)."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests/music_symbolic"))
from test_patterns import FIXTURES, lead  # noqa
from scripts.music_symbolic import patterns
from scripts.music_symbolic.score import build_song
NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
d = Path(tempfile.mkdtemp())
for k, v in FIXTURES.items():
    song = build_song(lead(d, k, **v))
    rh = "anticipate" if k == "dorian" else "charleston"
    notes = patterns.play(song, "jazz_swing" if k != "dorian" else "soul_jazz_riff", "comp", lambda c: patterns.comp(c, rh))
    print(k, song.form["key"], patterns.comp_rules(song, notes))
    on = sorted({n.onset for n in notes})
    at = patterns.readings_by_time(song)
    mel = patterns.melody_of(song)
    for t in on:
        g = sorted(n.pitch for n in notes if n.onset == t)
        r = [n.role for n in notes if n.onset == t][0]
        print(f"  {t:5.1f} {at(t + (0.5 if r == 'comp_ant' else 0)).symbol:7s} {r:8s}", " ".join(f"{NAMES[p % 12]}{p // 12 - 1}" for p in g),
              "| mel", " ".join(f"{NAMES[p % 12]}{p // 12 - 1}" for p in patterns._sounding(mel, t, t + 0.5)))
