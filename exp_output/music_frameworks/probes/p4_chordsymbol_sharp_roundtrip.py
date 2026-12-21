"""Probe: does a sharp-rooted chord symbol survive music21 MusicXML export and re-import?
Found via p3: yue2_ru_s2.musicxml (source ABC K:D#m, chords D#m G#m6 A#7) carries root-step D/G/A and no root-alter."""
import sys, tempfile, pathlib
from music21 import harmony, stream, converter
for sym in ["D#m", "G#m6", "A#7", "Bb7", "F#7"]:
    cs = harmony.ChordSymbol(sym)
    s = stream.Stream([cs]); p = pathlib.Path(tempfile.mkdtemp()) / "x.musicxml"; s.write("musicxml", fp=str(p))
    xml = p.read_text(); back = list(converter.parse(str(p)).recurse().getElementsByClass(harmony.ChordSymbol))[0]
    alter = "<root-alter>" in xml
    print(sym, "root", cs.root().name, "pcs", sorted(x.pitchClass for x in cs.pitches), "| xml root-alter:", alter, "| back root", back.root().name)
