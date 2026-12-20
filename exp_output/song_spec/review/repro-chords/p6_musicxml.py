"""Probe 6: to_musicxml.chord_symbol for extended chords. For each symbol: which path (music21 / fallback), then write
all into one MusicXML file and read the <harmony> elements back (root, kind, kind@text, bass, degrees).
Run: uv run --no-project --with pronouncing --with music21 python exp_output/song_spec/review/repro-chords/p6_musicxml.py"""
import sys, xml.etree.ElementTree as ET
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from music21 import stream, note, harmony
from scripts.music_spec.spec import parse_chord
from scripts.music_spec.to_musicxml import chord_symbol

SYMS = ["G9", "G11", "G13", "Gm11", "Cadd9", "C6/9", "C6/9/E", "Cmaj9", "Cmaj7#11", "G13sus4", "G7b9", "G7#9", "G7alt",
        "G7(b9,#11)", "Gaug7", "C5", "Csus2", "Csus4", "Bø7", "Bm7b5", "Cdim7", "Co7", "Cm(maj7)", "CmM7", "Caug", "C+",
        "Bb13", "Bbm7b5", "Ebadd9", "Bbb13", "F##7b9", "Cb9", "Ebmaj9/G", "Abmaj7#11/C", "Bb7b9/D", "Fm11", "Dm9", "CM7", "C-7"]
out = REPO / "exp_output/song_spec/review/repro-chords/p6_out.musicxml"
s = stream.Stream()
rows = []
for sym in SYMS:
    c = parse_chord(0, sym)
    try:
        cs = chord_symbol(c)
    except Exception as e:
        rows.append((sym, f"chord_symbol RAISED {e!r}"))
        continue
    path = "music21" if cs.figure and cs.figure.replace("-", "b") == sym or getattr(cs, "_figure", None) == sym else "fallback?"
    pcs = sorted({p.pitchClass for p in cs.pitches})
    rows.append((sym, f"figure={cs.figure!r} root={cs.root().name} bass={cs.bass().name if cs.bass() else None} "
                       f"kind={cs.chordKind!r} kindStr={cs.chordKindStr!r} pcs_ok={set(pcs) == set(c.pcs)}"))
    cs.writeAsChord = False
    s.append(cs)
    s.append(note.Note("C4", quarterLength=1))
s.write("musicxml", fp=str(out))
for r in rows:
    print(r[0].ljust(14), r[1])
print("\nharmony elements read back from", out.name)
root = ET.parse(out).getroot()
for h, sym in zip(root.iter("harmony"), [r[0] for r in rows if "RAISED" not in r[1]]):
    rs = h.find("root/root-step").text; ra = h.find("root/root-alter")
    k = h.find("kind"); b = h.find("bass/bass-step"); ba = h.find("bass/bass-alter")
    degs = [(d.find("degree-value").text, (d.find("degree-alter").text if d.find("degree-alter") is not None else "0"),
             d.find("degree-type").text) for d in h.findall("degree")]
    print(sym.ljust(14), "root", rs + ("" if ra is None else f"({ra.text})"), "kind", k.text, "text=", k.get("text"),
          "bass", None if b is None else b.text + ("" if ba is None else f"({ba.text})"), "deg", degs)
