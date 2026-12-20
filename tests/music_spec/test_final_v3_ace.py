"""final_v3 ACE helpers: the duration rule for 24-line songs with one-bar hook lines, captions, workflows.

Run: uv run --no-project --with pytest --with pronouncing python -I -m pytest tests/music_spec/test_final_v3_ace.py -q
"""
import importlib.util
import sys
from argparse import Namespace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "exp_output/final_v3/scripts"))
import ace_common as C  # noqa: E402
import run_ace  # noqa: E402


def _old_rule():
    spec = importlib.util.spec_from_file_location("rg", REPO / "exp_output/ace_aas/scripts/run_generation.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_rule_equals_the_earlier_rule_when_no_line_is_short():
    """v3 has no short line: same seconds as ace_aas duration_rule on the cleaned text (24 lines x 2 bars)."""
    old = _old_rule()
    for lang in ("en", "ru"):
        p = REPO / f"data/song_spec/lyrics/umka.v3.{lang}.txt"
        assert C.line_bars(p) == [2] * 24
        assert C.duration_rule(p) == old.duration_rule(old.umka_lyrics(lang, f"data/song_spec/lyrics/umka.v3.{{lang}}.txt")) == 189.0


def test_hook_lines_get_one_bar():
    """v3b: the six 4-syllable 'Umka, I'm here' lines get 1 bar, everything else 2: 42 bars = 152.7 s + 14 s."""
    for lang in ("en", "ru"):
        bars = C.line_bars(REPO / f"data/song_spec/lyrics/umka.v3b.{lang}.txt")
        assert bars.count(1) == 6 and bars.count(2) == 18
        assert [i for i, b in enumerate(bars) if b == 1] == [4, 6, 12, 14, 20, 22]
        assert C.duration_rule(REPO / f"data/song_spec/lyrics/umka.v3b.{lang}.txt") == 167.0


def test_rule_on_a_small_file(tmp_path):
    p = tmp_path / "x.en.txt"
    p.write_text("lang: en\n[verse]\n+Um-ka, I'm h+ere,\nthe l+ight is l+ow and s+oft and w+arm.\n", encoding="utf-8")
    assert C.line_bars(p) == [1, 2]
    assert C.duration_rule(p, bpm=60, intro_s=0, outro_s=0) == 12.0


def test_captions_and_lyrics():
    assert "dry close-mic" in C.caption("dry", 66) and "intimate warm female vocal" not in C.caption("dry", 66)
    assert C.caption("capA_dry", 65).endswith("65 bpm") and "drums" in C.CAPTIONS["capB_dry"]
    assert "alto" in C.CAPTIONS["capA_dry_low"]
    ru = C.ace_lyrics_text("v3_ru", "plain")
    assert "+" not in ru and "-" not in ru.replace(" - ", "") and ru.startswith("[verse]")
    assert "\u0301" in C.ace_lyrics_text("v3_ru", "acute")


def test_plain_workflow_uses_the_rule_and_the_lm(tmp_path):
    a = Namespace(mode="plain", song="v3b_en", caption="dry", lyric_mode="plain", seconds_resolved=167.0,
                  keyscale="Eb major", keyscale_given=False, suffix="", no_aas=False, strength=1.0, timbre_ref=None,
                  guide=None)
    tag = run_ace.make_tag(a, 7)
    assert tag == "v3b_en_plain_dry_d167_s7"
    wf, meta = run_ace.workflow(a, 7, tag)
    enc = wf["2"]["inputs"]
    assert enc["generate_audio_codes"] is True and enc["duration"] == 167.0 and wf["4"]["inputs"]["seconds"] == 167.0
    assert enc["language"] == "en" and "Umka, I'm here" in enc["lyrics"] and wf["6"]["inputs"]["seed"] == 7
    assert meta["score_midi"] is None and "20" not in wf


def test_cover_workflow_takes_bpm_key_length_from_the_guide(tmp_path):
    g = tmp_path / "g.json"
    audio = tmp_path / "g.flac"
    audio.write_bytes(b"x")
    g.write_text('{"name": "v3_en_c1", "bpm": 64, "seconds": 150.5, "keyscale": "C major", '
                 f'"audio": "{audio}", "score_midi": "s.mid"}}')
    run_ace.COMFY = tmp_path  # stage_input copies here
    a = Namespace(mode="cover", song="v3_en", caption="capA_dry", lyric_mode="acute", guide=str(g), strength=0.7,
                  timbre_ref=None, suffix="", no_aas=True)
    tag = run_ace.make_tag(a, 2)
    assert tag == "v3_en_cover_capA_dry_l-acute_g-v3_en_c1_cs0.70_t-none_s2"
    wf, meta = run_ace.workflow(a, 2, tag)
    enc = wf["2"]["inputs"]
    assert enc["generate_audio_codes"] is False and enc["bpm"] == 64 and enc["keyscale"] == "C major"
    assert enc["duration"] == 150.5 and enc["tags"].endswith("64 bpm")
    assert wf["20"]["inputs"]["cover_strength"] == 0.7 and wf["20"]["inputs"]["timbre_mode"] == "none"
    assert wf["6"]["inputs"]["model"] == ["20", 0] and meta["score_midi"] == str(tmp_path / "s.mid") and "9" not in wf


def test_timbre_refs_with_a_shared_prefix_get_different_tags(tmp_path):
    """Review finding 1 (probe p2): refs named after plain takes of one cell shared the 24-char prefix, so the
    second cover was skipped as already rendered."""
    g = tmp_path / "g.json"
    g.write_text('{"name": "v3_en_c1", "bpm": 64, "seconds": 150.5, "keyscale": "C major", "audio": "a.flac", '
                 '"score_midi": "s.mid"}')
    tags = set()
    for s in (101, 107):
        a = Namespace(mode="cover", song="v3_en", caption="dry", lyric_mode="plain", guide=str(g), strength=0.7,
                      timbre_ref=str(tmp_path / f"v3_en_plain_capA_dry_d189_s{s}_00001.flac"), suffix="")
        tags.add(run_ace.make_tag(a, 1))
    assert len(tags) == 2


def test_plain_tag_keeps_fractional_seconds():
    a = Namespace(mode="plain", song="v3_en", caption="dry", lyric_mode="plain", seconds_resolved=72.5,
                  keyscale="Eb major", keyscale_given=False, suffix="")
    assert "_d72.5_" in run_ace.make_tag(a, 1)
