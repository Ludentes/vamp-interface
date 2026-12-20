"""Symbolic spike, step 2-3a: verse score + piano score from the song spec.

Reads data/song_spec/drafts/staged/ru_S1.* through the repo's own spec loader and MusicXML exporter
(scripts/music_spec, imported, not edited), keeps the first verse (bars 1-8), and writes into OUT:

  verse.musicxml          vocal melody + <lyric syllabic> + chord symbols, flat 66 bpm (exporter output, bars 1-8)
  verse_alter.musicxml    same, one note given <alter>0.5</alter> (quarter-tone probe for check d)
  verse_score.json        notes in score time (onset/dur in quarters, midi pitch, syllable, word index)
  piano_score.mid         simple left-hand broken-chord piano part from the chord track, 66 bpm, one instrument
  validation.json         music21 round trip + syllable count vs the lyrics sidecar

Run from the repo root:
  uv run --no-project --with music21 --with numpy --with pronouncing --with miditoolkit \
      python exp_output/song_spec/symbolic_spike/scripts/make_score.py OUT
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from scripts.music_spec.spec import load_draft  # noqa: E402
from scripts.music_spec.to_musicxml import syllables_by_note, to_score  # noqa: E402

DRAFT = REPO / "data/song_spec/drafts/staged/ru_S1.abc"
LYRICS = REPO / "data/song_spec/drafts/staged/ru_S1.lyrics.json"
BARS = 8
ALTER_NOTE = 9  # 0-based note index in the verse that gets alter=0.5 (G4 "на", a 2-beat note)


def main(out: Path) -> int:
    from music21 import converter, stream
    out.mkdir(parents=True, exist_ok=True)
    spec = load_draft(DRAFT)
    end_q = spec.bars[BARS - 1][0] + spec.bars[BARS - 1][1]

    # Vocal: the exporter's own score, cut to bars 1-8.
    full = to_score(spec)
    verse = stream.Score()
    verse.metadata = full.metadata
    verse.insert(0, full.parts[0].measures(1, BARS))
    vx = out / "verse.musicxml"
    verse.write("musicxml", fp=str(vx))

    lyr = syllables_by_note(spec)
    notes = [n for n in spec.notes if n.onset < end_q - 1e-9]
    words, w = [], -1
    for n in notes:
        text, kind = lyr.get(id(n), ("", "single"))
        if kind in ("single", "begin"):
            w += 1
        words.append({"onset_q": n.onset, "dur_q": n.dur, "pitch": n.pitch, "syllable": text,
                      "syllabic": kind, "word": w})
    (out / "verse_score.json").write_text(json.dumps(
        {"bpm": spec.bpm, "bars": BARS, "end_q": end_q, "notes": words}, ensure_ascii=False, indent=1))

    # Validation: round trip, syllables vs the lyrics sidecar (first 4 lines = the verse).
    back = converter.parse(str(vx))
    bnotes = [n for n in back.parts[0].recurse().notes if n.isNote]
    got_syl = [l.text for n in bnotes for l in n.lyrics]
    got_kind = [l.syllabic for n in bnotes for l in n.lyrics]
    side = json.loads(LYRICS.read_text())["lines"][:4]
    want_syl = [s for line in side for s in line.split()]
    val = {
        "notes_spec": len(notes), "notes_roundtrip": len(bnotes),
        "pitches_equal": [n.pitch.midi for n in bnotes] == [n.pitch for n in notes],
        "durations_equal": [round(float(n.quarterLength), 4) for n in bnotes] == [round(n.dur, 4) for n in notes],
        "syllables_roundtrip": len(got_syl), "syllables_sidecar": len(want_syl),
        "syllables_equal": got_syl == want_syl,
        "syllable_mismatches": [(i, a, b) for i, (a, b) in enumerate(zip(got_syl, want_syl)) if a != b],
        "syllabic_kinds": {k: got_kind.count(k) for k in set(got_kind)},
        "measures": len(back.parts[0].getElementsByClass("Measure")),
    }
    (out / "validation.json").write_text(json.dumps(val, ensure_ascii=False, indent=1))
    print(json.dumps(val, ensure_ascii=False))

    # Check (d): one note with alter=0.5, by editing the written XML (music21 would re-spell it).
    import xml.etree.ElementTree as ET
    tree = ET.parse(vx)
    xnotes = [n for n in tree.iter("note") if n.find("pitch") is not None]
    p = xnotes[ALTER_NOTE].find("pitch")
    alter = p.find("alter")
    if alter is None:
        alter = ET.Element("alter")
        p.insert(1, alter)
    alter.text = "0.5"
    tree.write(out / "verse_alter.musicxml", encoding="UTF-8", xml_declaration=True)

    # Piano: left-hand broken chords (eighths) from the chord track, sustain pedal per chord.
    import miditoolkit as mt
    tpb = 480
    mid = mt.MidiFile(ticks_per_beat=tpb)
    mid.tempo_changes = [mt.TempoChange(spec.bpm, 0)]
    mid.time_signature_changes = [mt.TimeSignature(4, 4, 0)]
    inst = mt.Instrument(program=0, name="Piano LH")
    chords = [c for c in spec.chords if c.time < end_q - 1e-9]
    for i, c in enumerate(chords):
        c_end = chords[i + 1].time if i + 1 < len(chords) else end_q
        root = 36 + (c.root - 36) % 12  # C2..B2
        if root > 41:
            root -= 12  # keep the bass between F#1 and F2..
        pcs = sorted(c.pcs, key=lambda pc: (pc - c.root) % 12)
        third = next(((pc - c.root) % 12 for pc in pcs if (pc - c.root) % 12 in (3, 4)), 4)
        fifth = 7
        seventh = next(((pc - c.root) % 12 for pc in pcs if (pc - c.root) % 12 in (10, 11)), None)
        pattern = [0, fifth, 12, 12 + third, 12 + fifth, 12 + third, 12, fifth]
        if seventh is not None:
            pattern[4] = seventh + 12
        t, k = c.time, 0
        while t < c_end - 1e-9:
            dur = min(0.5, c_end - t)
            s = round(t * tpb)
            # each note held a quarter (finger legato, never overlapping its own repeat); pedal adds the rest
            inst.notes.append(mt.Note(velocity=64 if k % 4 else 72, pitch=root + pattern[k % 8],
                                      start=s, end=round(min(t + 1.0, c_end) * tpb) - 1))
            t += 0.5
            k += 1
        inst.control_changes.append(mt.ControlChange(64, 0, max(0, round(c.time * tpb) - 1)))
        inst.control_changes.append(mt.ControlChange(64, 127, round(c.time * tpb) + 20))
    inst.control_changes.append(mt.ControlChange(64, 0, round(end_q * tpb)))
    mid.instruments = [inst]
    mid.dump(str(out / "piano_score.mid"))
    print("chords", [(c.time, c.symbol) for c in chords])
    return 0 if val["pitches_equal"] and val["syllables_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
