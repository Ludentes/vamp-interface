"""MusicXML round trip of declared keys and chord readings (composer-fundamentals plan Task 16, F25; Task 26
extends it with metre).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec/test_roundtrip.py -q
"""
import re
import sys
from pathlib import Path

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
    assert "<kind>major-seventh</kind>" in text
    path.write_text(text.replace("<kind>major-seventh</kind>", "<kind>dominant</kind>", 1), encoding="utf-8")
    assert roundtrip_readings(spec, path) == ["chord 0: declared Imaj7, read I7"]
