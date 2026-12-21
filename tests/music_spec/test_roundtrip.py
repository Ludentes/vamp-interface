"""MusicXML round trip of declared keys and chord readings (composer-fundamentals plan Task 16, F25; Task 26
extends it with metre).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec/test_roundtrip.py -q
"""
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec.to_musicxml import check_roundtrip, roundtrip_readings, to_score  # noqa: E402
from test_keys import LEAD_BRIDGE_IN_F, LEAD_F_DORIAN, compose_and_load  # noqa: E402


def export(spec, path: Path) -> Path:
    to_score(spec).write("musicxml", fp=str(path))
    return path


def test_two_keys_round_trip(tmp_path):
    spec = compose_and_load(tmp_path, LEAD_BRIDGE_IN_F)
    assert [str(k) for _, k in spec.keys] == ["C", "F"]
    assert check_roundtrip(spec, export(spec, tmp_path / "two.musicxml")) == []


def test_dorian_round_trips(tmp_path):
    spec = compose_and_load(tmp_path, LEAD_F_DORIAN)
    path = export(spec, tmp_path / "dorian.musicxml")
    assert check_roundtrip(spec, path) == []
    readings = roundtrip_readings(spec, path)
    assert isinstance(readings, list) and all(r.startswith("chord ") for r in readings)


def test_removed_key_signature_is_named(tmp_path):
    spec = compose_and_load(tmp_path, LEAD_BRIDGE_IN_F)
    path = export(spec, tmp_path / "doctored.musicxml")
    text = path.read_text(encoding="utf-8")
    path.write_text(re.sub(r"<key>.*?</key>", "", text, flags=re.S), encoding="utf-8")
    problems = check_roundtrip(spec, path)
    assert any(p.startswith("key at q") and "declared F" in p for p in problems), problems


def test_a_major_seventh_lost_in_export_is_reported(tmp_path):
    """Review fix round 1: a Cmaj7 that comes back as C7 changes its figure (Imaj7 -> I7), so the readings see it."""
    spec = compose_and_load(tmp_path, LEAD_BRIDGE_IN_F.replace("chords: C | G7 | C F | G7 C",
                                                               "chords: Cmaj7 | G7 | C F | G7 C"))
    path = export(spec, tmp_path / "maj7.musicxml")
    assert roundtrip_readings(spec, path) == []
    text = path.read_text(encoding="utf-8")
    # the kind carries our symbol as its text since final review M1 (<kind text="maj7">, built from our parse)
    kind = re.search(r"<kind[^>]*>major-seventh</kind>", text)
    assert kind
    path.write_text(text.replace(kind.group(0), "<kind>dominant</kind>", 1), encoding="utf-8")
    assert roundtrip_readings(spec, path) == ["chord 0: declared Imaj7, read I7"]


# Task 26: the meter with its beat groups per bar (5/4 as 3+2 is written <beats>3+2</beats> and read back as 3/4+2/4)
LEAD_FIVE_FOUR = """meter: 5/4
groups: 3+2
key: C
bpm: 90
lyrics: {lyr}
% verse
chords: C | G7 | C | G7
the:E4:2 light:G4:4 is:F4:4 low:E4:8 ~:2
the:D4:2 night:F4:4 is:E4:4 slow:C4:8 ~:2
% bridge
chords: C | G7 | C | G7
the:E4:2 wind:G4:4 is:F4:4 cold:E4:8 ~:2
the:D4:2 star:F4:4 is:E4:4 gold:C4:8 ~:2
"""
LEAD_SIX_EIGHT = """meter: 6/8
key: C
bpm: 90
lyrics: {lyr}
% verse
chords: C | G7 | C | G7
the:E4:1 light:G4:2 is:F4:3 low:E4:4 ~:2
the:D4:1 night:F4:2 is:E4:3 slow:C4:4 ~:2
% bridge
chords: C | G7 | C | G7
the:E4:1 wind:G4:2 is:F4:3 cold:E4:4 ~:2
the:D4:1 star:F4:2 is:E4:3 gold:C4:4 ~:2
"""


@pytest.mark.parametrize("lead,want", [(LEAD_FIVE_FOUR, "<beats>3+2</beats>"), (LEAD_SIX_EIGHT, "<beats>6</beats>")])
def test_meter_with_groups_round_trips(tmp_path, lead, want):
    spec = compose_and_load(tmp_path, lead)
    path = export(spec, tmp_path / "m.musicxml")
    assert want in path.read_text(encoding="utf-8")
    assert check_roundtrip(spec, path) == []


def test_lost_grouping_is_named(tmp_path):
    spec = compose_and_load(tmp_path, LEAD_FIVE_FOUR)
    path = export(spec, tmp_path / "m.musicxml")
    path.write_text(path.read_text(encoding="utf-8").replace("<beats>3+2</beats>", "<beats>5</beats>"), encoding="utf-8")
    assert "meter at q0: declared 5/4 (3+2), read 5/4" in check_roundtrip(spec, path)


def test_chord_symbols_are_built_from_our_parse_not_parsed_by_music21(tmp_path, monkeypatch):
    """Kirill's ruling (final review M1): music21 never parses our chord-symbol strings. A ChordSymbol made from a
    positional figure string fails here; the export still writes every chord, built from root and kind."""
    from music21 import harmony
    from scripts.music_spec import to_musicxml
    real = harmony.ChordSymbol

    class Guard(real):
        def __init__(self, figure=None, **kw):
            if figure is not None:
                raise AssertionError(f"music21 asked to parse the chord string {figure!r}")
            super().__init__(**kw)
    monkeypatch.setattr(harmony, "ChordSymbol", Guard)
    spec = compose_and_load(tmp_path, LEAD_BRIDGE_IN_F)
    syms = [to_musicxml.chord_symbol(c) for c in spec.chords]
    assert syms and all(isinstance(s, Guard) for s in syms)
    assert [s.root().pitchClass for s in syms] == [c.root for c in spec.chords]
