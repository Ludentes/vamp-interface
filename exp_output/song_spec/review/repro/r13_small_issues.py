# Shows several low-severity issues: mid-score key change ignored (G3/cadence use the first K: only); "m(maj7)" final chord counted as major
# in cadence; G4 passes a bar whose sung notes precede its first chord; G5 exempts leaps across a line break; punctuation-only lyric line.
import sys; sys.path.insert(0, ".")
from scripts.music_spec.spec import from_abc, Spec, Note, parse_chord
from scripts.music_spec.score_spec import gates, harmony_scores
from scripts.music_spec.lyrics import parse_lyrics
H = 'X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=60\nV: Vocal clef=treble name="Vocal Melody" snm="Vocal"\nV: Ins clef=treble name="Ins Melody" snm="Inst."\nK:{k}\n'
# 1) key change: second half in F# major (all notes in F#), declared C first
abc = H.format(k="C") + "V: Vocal\n\"C\"c8d8e8f8|\nV: Ins\nZ|\nV: Vocal\nK:F#\n\"F#\"F8G8A8B8|\"F#\"c8d8e8f8|\"F#\"F8G8A8B8|\nV: Ins\nK:F#\nZ3|\n"
s = from_abc(abc)
print("1) spec.key =", s.key, "; G3 =", gates(s)["G3_key"], "(notes in F# major after [K:F#] judged against C)")
# 2) m(maj7) final chord in a minor key
s = Spec("x", 60, "Am", [(0.0, 4.0, (4, 4)), (4.0, 4.0, (4, 4))], [Note(0, 69, 4), Note(4, 69, 4)],
         [parse_chord(0.0, "E7"), parse_chord(4.0, "Am(maj7)" if False else "Am")])
a = harmony_scores(s)["cadence"]
s.chords[1] = parse_chord(4.0, "Am(maj7)")
print("2) cadence with final Am =", a, "; with final Am(maj7) =", harmony_scores(s)["cadence"])
# 3) G4: first chord appears on beat 3 of bar 1, sung notes on beats 1-2 have no chord
abc = H.format(k="C") + "V: Vocal\nc8d8\"C\"e8f8|\nV: Ins\nZ|\nV: Vocal\nc8d8e8f8|\nV: Ins\nZ|\nV: Vocal\nc8d8e8f8|\nV: Ins\nZ|\n"
print("3) G4 =", gates(from_abc(abc))["G4_chords"], "(beats 1-2 of bar 1 sung without a chord)")
# 4) G5: a 19-semitone leap across a line break is not checked
s = Spec("x", 60, "C", [(0.0, 4.0, (4, 4))], [Note(0, 60, 1, "a", 0), Note(1, 79, 1, "b", 1)], [parse_chord(0, "C")])
print("4) G5 =", gates(s)["G5_singable"], "(19 st leap between lines, no rest)")
# 5) punctuation-only line
lyr = parse_lyrics("lang: en\n[verse]\nhel+lo there\n—\nsec+ond line\n")
print("5) lines =", lyr.lines, "-> an empty lyric line is created; G1 line count expects", len(lyr.lines))
