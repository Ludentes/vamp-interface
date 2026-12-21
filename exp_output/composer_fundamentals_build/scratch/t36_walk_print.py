"""Print the walking bass of the test fixtures (Task 36 eyeball check)."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests/music_symbolic"))
from test_patterns import FIXTURES, lead  # noqa
from scripts.music_symbolic import patterns
from scripts.music_symbolic.score import build_song
from scripts.music_spec.harmony import KeySpec
NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
d = Path(tempfile.mkdtemp())
for k, v in FIXTURES.items():
    song = build_song(lead(d, k, **v))
    notes = patterns.play(song, "jazz_swing", "bass", patterns.walking_bass)
    print(k, song.form["key"], patterns.walking_rules(song, notes))
    for b0, bl, _ in song.spec.bars:
        bar = [n for n in notes if b0 <= n.onset < b0 + bl]
        ch = [c.symbol for c in song.chords if b0 <= c.time < b0 + bl]
        print(f"  {b0:5.1f} {' '.join(ch):14s}", " ".join(f"{NAMES[n.pitch % 12]}{n.pitch // 12 - 1}" for n in bar))
