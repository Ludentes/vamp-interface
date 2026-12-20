# Shows: chord list of yue2/ru_s2 and why rotating chord symbols leaves chord_tone_fit unchanged.
import sys; sys.path.insert(0, ".")
from scripts.music_spec.spec import load_draft
s = load_draft("data/song_spec/drafts/yue2/ru_s2.abc")
print(s.key, s.tonic, sorted(s.scale))
print([(c.time, c.symbol, sorted(c.pcs)) for c in s.chords][:12])
print("notes", [(n.onset, n.pitch % 12) for n in s.notes][:12])
