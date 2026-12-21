"""Declared keys per section through the lead sheet, the ABC, the sidecar and G0 (composer-fundamentals design,
*Keys per section*; plan Task 10).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec/test_keys.py -q
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import compose, score_spec  # noqa: E402
from scripts.music_spec.harmony import KeySpec, parse_key  # noqa: E402
from scripts.music_spec.spec import load_draft  # noqa: E402

LYRIC = "lang: en\n[verse]\nThe l+ight is l+ow.\nThe n+ight is sl+ow.\n[bridge]\nThe w+ind is c+old.\nThe st+ar is g+old.\n"

LEAD_F_DORIAN = """meter: 4/4
key: F dorian
bpm: 80
lyrics: {lyr}
% verse
chords: Fm7 | Bb7 | Fm7 | Bb7
the:F4:2 light:Ab4:2 is:C5:4 low:Bb4:8
the:Ab4:2 night:G4:2 is:F4:4 slow:F4:8
% bridge
chords: Fm7 | Bb7 | Dm7 | Fm7
the:F4:2 wind:Ab4:2 is:C5:4 cold:D5:8
the:C5:2 star:Bb4:2 is:Ab4:4 gold:F4:8
"""

LEAD_BRIDGE_IN_F = """meter: 4/4
key: C
bpm: 80
lyrics: {lyr}
% verse
chords: C | G7 | C F | G7 C
the:E4:2 light:G4:2 is:F4:4 low:D4:8
the:E4:2 night:D4:2 is:C4:4 slow:C4:8
% bridge
key: F
chords: F | C7 | F Bb | C7 F
the:A4:2 wind:C5:2 is:Bb4:4 cold:G4:8
the:A4:2 star:G4:2 is:F4:4 gold:F4:8
"""

LEAD_MIDLINE_CHANGE = """meter: 4/4
key: C
bpm: 80
lyrics: {lyr}
% verse
chords: C | G7 | C | C
the:E4:2 light:G4:2 is:F4:4 low:D4:8
the:E4:2 night:D4:2 is:C4:4 [K:G] slow:B3:8
% bridge
chords: G | D7 | G | G
the:B4:2 wind:D5:2 is:C5:4 cold:A4:8
the:B4:2 star:A4:2 is:G4:4 gold:G4:8
"""

LEAD_PIVOT_TO_G = """meter: 4/4
key: C
bpm: 80
lyrics: {lyr}
% verse
chords: C | G7 | Am | C
the:E4:2 light:G4:2 is:F4:4 low:D4:8
the:E4:2 night:D4:2 is:C4:4 slow:C4:8
key: G
chords: D7 | G | D7 | G
the:A4:2 wind:C5:2 is:B4:4 cold:A4:8
the:F#4:2 star:A4:2 is:A4:4 gold:G4:8
"""


def compose_and_load(tmp_path, lead):
    lyr = tmp_path / "t.en.txt"
    lyr.write_text(LYRIC, encoding="utf-8")
    abc, side = compose.build(lead.format(lyr=lyr))
    (tmp_path / "d.abc").write_text(abc, encoding="utf-8")
    (tmp_path / "d.lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    return load_draft(tmp_path / "d.abc")


def load_with_bad_keys(tmp_path):
    compose_and_load(tmp_path, LEAD_BRIDGE_IN_F)
    side_path = tmp_path / "d.lyrics.json"
    side = json.loads(side_path.read_text(encoding="utf-8"))
    side["keys"] = [[0.0, "C"], [16.0, "G"]]          # the ABC says F at bar 5
    side_path.write_text(json.dumps(side), encoding="utf-8")
    return load_draft(tmp_path / "d.abc")


def test_old_sidecar_reads_as_before():
    s = load_draft(REPO / "data/song_spec/drafts/umka_v3/v3_ru_c1.abc")
    assert s.keys == [(0.0, parse_key(s.key))] and s.key_at(10.0) == parse_key(s.key)


def test_lead_sheet_mode_roundtrip(tmp_path):
    spec = compose_and_load(tmp_path, LEAD_F_DORIAN)          # "key: F dorian" in the head
    assert "K:Cm" in spec.abc_text and spec.key_at(0) == KeySpec("F", "dorian")
    assert json.loads((tmp_path / "d.lyrics.json").read_text())["keys"] == [[0.0, "F dorian"]]


def test_section_key_written_to_abc_and_sidecar(tmp_path):
    spec = compose_and_load(tmp_path, LEAD_BRIDGE_IN_F)
    assert "K:F" in spec.abc_text and spec.keys == [(0.0, parse_key("C")), (16.0, parse_key("F"))]
    assert spec.key_at(15.9) == parse_key("C") and spec.key_at(16.0) == parse_key("F") and spec.key == "C"


def test_key_change_at_section_start_passes_g0(tmp_path):
    assert score_spec.gates(compose_and_load(tmp_path, LEAD_BRIDGE_IN_F))["G0_parse"] is None


def test_key_change_mid_line_fails_g0(tmp_path):
    assert "inside line" in score_spec.gates(compose_and_load(tmp_path, LEAD_MIDLINE_CHANGE))["G0_parse"]


def test_pivot_modulation_to_v_passes(tmp_path):
    assert score_spec.gates(compose_and_load(tmp_path, LEAD_PIVOT_TO_G))["G0_parse"] is None


def test_change_between_lines_without_a_pivot_fails(tmp_path):
    lead = LEAD_PIVOT_TO_G.replace("chords: C | G7 | Am | C", "chords: C | G7 | Am | E7")   # E7 is not in G
    assert "pivot" in score_spec.gates(compose_and_load(tmp_path, lead))["G0_parse"]


def test_sidecar_abc_disagreement_named(tmp_path):
    assert "sidecar key" in score_spec.gates(load_with_bad_keys(tmp_path))["G0_parse"]
