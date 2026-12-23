"""The renderer, MusicXML and ACE keyscale read the declared key, modes included (composer-fundamentals design,
*Keys per section*; plan Task 12).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_symbolic/test_keys_render.py -q
"""
import dataclasses
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import compose  # noqa: E402
from scripts.music_spec.harmony import KeySpec, parse_key  # noqa: E402
from scripts.music_spec.spec import load_draft, parse_chord  # noqa: E402
from scripts.music_spec.to_musicxml import to_score  # noqa: E402
from scripts.music_symbolic import guide  # noqa: E402
from scripts.music_symbolic.score import build_song, transpose_chord, transpose_key  # noqa: E402

# The committed v3 builds (exp_output/final_v3/builds/<build>/logs/score.json): draft, transposition and form.key,
# copied as literals; their chord names are read from the same committed logs.
EXPECTED_KEYS = {
    "v3_en_c1": ("data/song_spec/drafts/umka_v3/v3_en_c1.abc", -10, "Eb -> F"),
    "v3_en_c1f": ("data/song_spec/drafts/umka_v3/v3_en_c1f.abc", -10, "Eb -> F"),
    "v3_en_c1f_t66": ("data/song_spec/drafts/umka_v3/v3_en_c1f.abc", -8, "Eb -> G"),
    "v3_en_c1f_t67": ("data/song_spec/drafts/umka_v3/v3_en_c1f.abc", -7, "Eb -> Ab"),
    "v3_ru_s1": ("data/song_spec/drafts/umka_v3/v3_ru_s1.abc", -10, "Eb -> F"),
    "v3_ru_s1_t67": ("data/song_spec/drafts/umka_v3/v3_ru_s1.abc", -7, "Eb -> Ab"),
    "v3b_en_r1f": ("data/song_spec/drafts/umka_v3b/v3b_en_r1f.abc", -8, "Eb -> G"),
    "v3b_en_r1f_t67": ("data/song_spec/drafts/umka_v3b/v3b_en_r1f.abc", -5, "Eb -> Bb"),
    "v3b_ru_c1f": ("data/song_spec/drafts/umka_v3b/v3b_ru_c1f.abc", -8, "Eb -> G"),
    "v3b_ru_c1f_t67": ("data/song_spec/drafts/umka_v3b/v3b_ru_c1f.abc", -5, "Eb -> Bb"),
}

LYRIC = "lang: en\n[verse]\nThe l+ight is l+ow.\nThe n+ight is sl+ow.\n"
LEAD_F_DORIAN = """meter: 4/4
key: F dorian
bpm: 80
lyrics: {lyr}
% verse
~:16
chords: Fm7 | Bb7 | Fm7 | Bb7 | Fm7 | Bb7
the:F4:2 light:Ab4:2 is:C5:4 low:Bb4:8
the:Ab4:2 night:G4:2 is:F4:4 slow:F4:8
"""


def dorian_draft(tmp_path):
    lyr = tmp_path / "t.en.txt"
    lyr.write_text(LYRIC, encoding="utf-8")
    abc, side = compose.build(LEAD_F_DORIAN.format(lyr=lyr))
    (tmp_path / "d.abc").write_text(abc, encoding="utf-8")
    (tmp_path / "d.lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    return load_draft(tmp_path / "d.abc")


@pytest.mark.parametrize("build", sorted(EXPECTED_KEYS))
def test_v3_build_keys_unchanged(build):
    draft, semis, key = EXPECTED_KEYS[build]
    song = build_song(load_draft(REPO / draft), transpose=semis)
    log = json.loads((REPO / "exp_output/final_v3/builds" / build / "logs/score.json").read_text(encoding="utf-8"))
    assert song.form["key"] == key and [[c.time, c.symbol] for c in song.chords] == log["chords"]


def test_build_song_modal_key(tmp_path):
    song = build_song(dorian_draft(tmp_path), transpose=2)
    assert song.form["key"] == "F dorian -> G dorian" and song.spec.key_at(0) == KeySpec("G", "dorian")
    assert "maj7" not in "".join(c.symbol for c in song.chords[-2:])   # a modal outro holds the tonic
    assert song.chords[-1].symbol == "Gm" and song.chords[-2].symbol == "Gm"


def test_transpose_key_and_chord_in_the_new_key():
    assert transpose_key(parse_key("F dorian"), 2) == KeySpec("G", "dorian")
    c = transpose_chord(parse_chord(0.0, "Bb7/Ab"), 2, parse_key("G dorian"), 1.0)
    assert c.symbol == "C7/Bb" and c.time == 1.0


def test_ace_keyscale():
    assert guide.ace_keyscale("Eb -> F") == "F major" and guide.ace_keyscale("Cm -> Dm") == "D minor"
    assert guide.ace_keyscale("F dorian -> G dorian") == "G minor"


def test_musicxml_key_carries_the_mode(tmp_path):
    k = to_score(dorian_draft(tmp_path)).recurse().getElementsByClass("Key").first()
    assert k.tonic.name == "F" and k.mode == "dorian"


def test_shift_spec_keeps_every_field(tmp_path):   # F5: dataclasses.replace, not a positional Spec(...)
    s = dorian_draft(tmp_path)
    out = build_song(s, transpose=2).spec
    assert {f.name for f in dataclasses.fields(out)} == {f.name for f in dataclasses.fields(s)}
    assert out.style == s.style and out.lyrics is s.lyrics      # the draft's two rest bars: no intro added
    assert out.keys == [(t, k.transposed(2)) for t, k in s.keys] == [(0.0, KeySpec("G", "dorian"))]


def test_shift_spec_moves_the_abc_key_changes_once():
    """The display key changes sit where the key changes sit: an intro used to move them twice (found by the playground
    exporter, 2026-12-23: G0 failed on every built song with a bridge in another key)."""
    from scripts.music_symbolic.score import build_song
    from scripts.music_spec.spec import load_draft
    song = build_song(load_draft("data/song_spec/drafts/fundamentals/jazz_ru_a1.abc"), transpose=5)
    assert len(song.spec.keys) > 1
    assert [t for t, _ in song.spec.abc_keys] == [t for t, _ in song.spec.keys]
    assert [k for _, k in song.spec.abc_keys] == [k.abc_key() for _, k in song.spec.keys]
