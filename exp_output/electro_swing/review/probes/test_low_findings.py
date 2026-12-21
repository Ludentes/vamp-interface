"""Review probes for the Low findings (each test fails now)."""
import contextlib
import dataclasses
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from scripts.music_spec import phrase_check, staged, styles  # noqa: E402
from scripts.music_spec import align as align_mod  # noqa: E402
from scripts.music_spec.compose import build  # noqa: E402
from scripts.music_spec.lyrics import load_lyrics  # noqa: E402
from scripts.music_spec.spec import attach_sidecar, from_abc  # noqa: E402


@contextlib.contextmanager
def push_style(name="probe_low"):
    st = dataclasses.replace(styles.COMMON_PRACTICE, name=name, push_offsets=(1.0, 0.5), max_push_share=0.3)
    styles.STYLES[name] = st
    try:
        yield st
    finally:
        del styles.STYLES[name]


def spec(tmp_path, body, lyric, style):
    lyr = tmp_path / "s.en.txt"
    lyr.write_text(lyric, encoding="utf-8")
    abc, side = build(f"meter: 4/4\nkey: C\nbpm: 80\nlyrics: {lyr}\n% verse\n{body}\n")
    s = attach_sidecar(from_abc(abc), side, load_lyrics(lyr))
    s.style = style
    return s


def test_phrase_check_final_function_ignores_the_push(tmp_path):
    """Line 1 ends 'low' at eighth 7 over G7 (a rest runs over the barline, where C arrives): pushed, weighed as the
    downbeat (1.0), but its harmonic function is still read at the onset (D), so the phrase 'ends on the downbeat
    over V' -- a combination no real phrase has. Expected: func read at the felt position (T)."""
    lyric = "lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"
    body = ("chords: C G7 | C | C\n~:1 the:E4:1 light:G4:2 is:F4:3 low:D4:1\n"
            "~:2 the:E4:2 night:G4:2 is:E4:2 long:C4:8")
    with push_style():
        s = spec(tmp_path, body, lyric, "probe_low")
        assert s.felt_onsets()
        ph = phrase_check.from_spec(s, "p").phrases[0]
        last = ph.notes[-1]
        assert last.weight == 1.0
        assert last.func == "T", last   # FAILS: 'D'


def test_unknown_style_in_later_validators_raises_keyerror(tmp_path):
    """validate_plan reports an unknown style in plain language; every other validator raises KeyError (style_of),
    so a hand-edited artifacts.json with a typo crashes the run instead of producing a violation."""
    lyr = tmp_path / "s.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow.\n", encoding="utf-8")
    L = staged.facts(lyr)
    a = {"style": "electro-swing", "plan": {"meter": "4/4", "key": "C", "bpm": 120, "climax_line": 1,
                                             "lines": [{"bars": 2, "group": "A"}]},
         "rhythm": {"lines": [{"rhythm": "~2 2 2 2 | 6 ~2"}]}}
    assert staged.validate_plan(L, a)[0].startswith("unknown style")
    v = staged.validate_rhythm(L, a)            # FAILS: raises KeyError
    assert v and "unknown style" in v[0]


def test_align_cli_drops_the_drafts_style(tmp_path, monkeypatch):
    """align.py's CLI aligns with spec.style (always common practice for a bare ABC: no --style option) and
    rewrites the sidecar without the 'style' key compose.py put there: re-aligning an electro_swing draft silently
    turns it back into common practice for every scorer."""
    lyr = REPO / "data/song_spec/lyrics/umka.en.txt"
    if not lyr.exists():
        pytest.skip("no lyrics")
    src = next(iter(sorted((REPO / "data/song_spec/drafts").rglob("*.abc"))))
    abc = tmp_path / src.name
    abc.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    side = json.loads(src.with_suffix(".lyrics.json").read_text(encoding="utf-8"))
    side["style"] = "electro_swing"
    abc.with_suffix(".lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    lyr_path = REPO / side["lyrics"]
    align_mod.main([str(abc), str(lyr_path)])
    after = json.loads(abc.with_suffix(".lyrics.json").read_text(encoding="utf-8"))
    assert after.get("style") == "electro_swing", after.keys()   # FAILS: key dropped


def test_electro_brief_does_not_describe_a_nocturne():
    """staged_run --style electro_swing without --song: every stage's brief describes 'a Chopin nocturne for
    intimate female voice and solo piano' next to the electro-swing rules (known, build report; still a footgun:
    the default could follow the style, or the CLI could require --song for a non-default style)."""
    from scripts.music_spec import staged_run
    lines = staged.facts(REPO / "data/song_spec/lyrics/umka.v3.en.txt")
    p = staged_run.prompt("plan", lines, {"style": "electro_swing"}, "en", "", None)
    assert "Electro-swing" in p
    assert "nocturne" not in p.lower()   # FAILS
