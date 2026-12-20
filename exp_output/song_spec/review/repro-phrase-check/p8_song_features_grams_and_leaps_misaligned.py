"""Shows song_features pairing intervals with the wrong notes' durations in 'repetition' n-grams after the first phrase, and pairing a leap with the next phrase's first interval in 'leap_recovery'."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec.phrase_check import Phrase, PNote, Song, song_features

# two identical phrases; durations differ inside each phrase so misalignment is visible
def phrase():
    return Phrase([PNote(1, 60, 1), PNote(0.5, 62, 0.5), PNote(0.5, 64, 0.5), PNote(2, 65, 1)], 1.0, 1.0)
s = Song("x", 0, False, [phrase(), phrase()])
notes = [n for p in s.phrases for n in p.notes]
ints = [b.midi - a.midi for p in s.phrases for a, b in zip(p.notes, p.notes[1:])]
print("notes", len(notes), "intervals", len(ints), "->", ints)
grams = [tuple(ints[k:k + 3]) + tuple(round(n.beats, 2) for n in notes[k:k + 4]) for k in range(len(ints) - 2)]
for g in grams:
    print(" gram", g)
print("phrase 2's own gram would be (2, 2, 1, 1.0, 0.5, 0.5, 2.0); present:", (2, 2, 1, 1.0, 0.5, 0.5, 2.0) in grams[1:])
print("repetition =", song_features(s)["repetition"], "(two identical phrases)")
# leap recovery across a phrase boundary
a = Phrase([PNote(1, 60, 1), PNote(1, 67, 1)], 1.0, 1.0)      # ends with a leap up of 5th
b = Phrase([PNote(1, 60, 1), PNote(1, 64, 1)], 1.0, 1.0)      # next phrase starts again, its first interval is +4
print("leap_recovery =", song_features(Song("y", 0, False, [a, b]))["leap_recovery"],
      "- the +7 leap is paired with phrase 2's +4 (not a recovery), the boundary jump 67->60 is ignored")
