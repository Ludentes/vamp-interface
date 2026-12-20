"""Staged composer on longer songs (final_v3: 24 lines, repeated sections, 1-bar hook lines) and staged_run options.

Run: uv run --no-project --with pytest --with pronouncing --with librosa python -I -m pytest tests/music_spec -q
"""
import copy
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import staged, staged_run  # noqa: E402
from scripts.music_spec.compose import build  # noqa: E402

PERIOD = "The l+ight is l+ow,\nThe n+ight is l+ong.\n"


def _period_artifacts():
    return {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 2,
                     "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}]},
            "harmony": {"lines": [{"chords": "C F | G", "cadence": "HC"}, {"chords": "C F | G C", "cadence": "PAC"}]},
            "skeleton": {"lines": [{"notes": "E4 F4 | D4"}, {"notes": "E4 F4 | D4 C4"}]},
            "rhythm": {"lines": [{"rhythm": "~2 2 2 2 | 6 ~2"}, {"rhythm": "~2 2 2 2 | 4 _2 ~2"}]},
            "surface": {"lines": [{"pitches": "E4 F4 E4 D4"}, {"pitches": "E4 F4 E4 D4 C4"}]},
            "style": "common_practice"}


def _abc_chords(abc: str) -> list[str]:
    body = abc.split("K:", 1)[1].split("\n", 1)[1]
    return re.findall(r'"([^"]+)"', body)


def test_assemble_gives_a_repeated_section_its_own_chords(tmp_path):
    """Regression (final_v3): assemble wrote, for each section block, the chords of every line with that section
    name, so with verse/chorus/verse/chorus the first verse block listed both verses' chords and compose.build
    shifted every chord after it. Each block must carry only its own lines' chords."""
    lyr = tmp_path / "song.en.txt"
    lyr.write_text("lang: en\n" + "".join(f"[{s}]\n{PERIOD}" for s in ("verse", "chorus", "verse", "chorus")),
                   encoding="utf-8")
    L = staged.facts(lyr)
    one = _period_artifacts()
    blocks = {"verse1": ("C F | G", "C F | G C"), "chorus1": ("C Am | G", "C Am | G C"),
              "verse2": ("C Dm | G", "C Dm | G C"), "chorus2": ("C Em | G", "C Em | G C")}
    a = copy.deepcopy(one)
    for stage in ("rhythm", "surface", "skeleton"):
        a[stage]["lines"] = one[stage]["lines"] * 4
    a["plan"]["lines"] = one["plan"]["lines"] * 4
    a["harmony"]["lines"] = [{"chords": c, "cadence": cad} for b in blocks.values()
                             for c, cad in zip(b, ("HC", "PAC"))]
    lead = staged.assemble(L, a, str(lyr))
    chord_lines = [l for l in lead.splitlines() if l.startswith("chords:")]
    assert len(chord_lines) == 4
    assert all(len(l.split("|")) == 4 for l in chord_lines), chord_lines   # 2 lines x 2 bars each
    abc, _ = build(lead)
    want = [s for b in blocks.values() for c in b for s in c.replace("|", " ").split()]
    assert _abc_chords(abc) == want


def _quatrain(tmp_path):
    lyr = tmp_path / "quatrain.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\nThe d+oor is sh+ut,\n"
                   "The r+oom is w+arm.\n", encoding="utf-8")
    return staged.facts(lyr)


@pytest.mark.parametrize("groups,ok", [
    (["A", "A'", "A", "A'"], True),
    (["A", "B", "A", "B'"], True),        # a contrasting second phrase is allowed now
    (["A", "A", "B", "B"], True),
    (["A", "B", "C", "D"], False),        # nobody shares
    (["A", "B", "A", "C"], False),        # line 2 and line 4 share with none of their partners
])
def test_parallel_lines_share_with_at_least_one_partner(tmp_path, groups, ok):
    """Regression (final_v3): every same-section similar pair had to share a melody, so a 4-line verse could only
    be one melody (A A' A A'). Now each parallel line must share with at least one partner."""
    L = _quatrain(tmp_path)
    assert len(staged.similar_lines(L)) == 6
    a = {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 1,
                  "lines": [{"bars": 2, "group": g} for g in groups]}, "style": "common_practice"}
    v = [x for x in staged.validate_plan(L, a) if "share a melody" in x]
    assert (v == []) == ok, v


def test_one_bar_hook_lines_fit_and_keep_their_own_group(tmp_path):
    """A 4-syllable hook line (v3b) fits one bar; it pairs only with its repeat, not with the 9-syllable lines."""
    lyr = tmp_path / "hook.en.txt"
    lyr.write_text("lang: en\n[chorus]\n+Um-ka, I'm h+ere,\njust a l+ight in the d+ark of the h+all.\n"
                   "+Um-ka, I'm h+ere,\nand I'm r+ea-dy the m+o-ment you c+all.\n", encoding="utf-8")
    L = staged.facts(lyr)
    assert staged.similar_lines(L) == [(0, 2), (1, 3)]
    a = {"plan": {"meter": "4/4", "key": "C", "bpm": 66, "climax_line": 2,
                  "lines": [{"bars": 1, "group": "A"}, {"bars": 2, "group": "B"}, {"bars": 1, "group": "A"},
                            {"bars": 2, "group": "B'"}]}, "style": "common_practice"}
    assert staged.validate_plan(L, a) == []
    a["plan"]["lines"][1]["bars"] = a["plan"]["lines"][3]["bars"] = 1
    assert any("do not fit in 1 bar" in x for x in staged.validate_plan(L, a))


def _fake_kimi(answers: dict, calls: list):
    def ask(text, log):
        stage = re.search(r"Stage now: (\w+)", text).group(1).lower()
        calls.append((stage, text))
        return "```json\n" + json.dumps(answers[stage]) + "\n```"
    return ask


def test_staged_run_lyrics_song_and_drafts_dir(tmp_path):
    """--lyrics/--song/--drafts-dir/--out-dir: the prompt uses the given lyric and song text, the lead records the
    lyric path and lands in the given drafts dir; the default lyric path is unchanged."""
    assert staged_run.lyrics_ref(None, "en") == "data/song_spec/lyrics/umka.en.txt"
    assert staged_run.lyrics_ref(REPO / "data/song_spec/lyrics/umka.v3.ru.txt", "ru") == \
        "data/song_spec/lyrics/umka.v3.ru.txt"
    lyr = tmp_path / "period.en.txt"
    lyr.write_text("lang: en\n[verse]\n" + PERIOD, encoding="utf-8")
    calls: list = []
    log = staged_run.run("en", "t1", "", 1, ask=_fake_kimi(_period_artifacts(), calls), lyrics=lyr,
                         song="A gentle song about a museum light.", drafts_dir=tmp_path / "drafts",
                         out_dir=tmp_path / "out")
    assert [c[0] for c in calls] == staged.STAGES
    assert "A gentle song about a museum light." in calls[0][1] and "Dasha" not in calls[0][1]
    lead = (tmp_path / "drafts/t1.lead").read_text()
    assert f"lyrics: {lyr.resolve()}" in lead and log["lead"].endswith("t1.lead")
    assert (tmp_path / "drafts/t1.abc").exists() and (tmp_path / "out/t1/artifacts.json").exists()


def test_staged_run_reuse_keeps_passing_stages_and_repairs_the_first_failing_one(tmp_path):
    """--reuse: stages that pass this lyric are kept without a model call; the first failing stage goes to the
    model as a previous answer with its violations; later stages are asked normally."""
    lyr = tmp_path / "period.en.txt"
    lyr.write_text("lang: en\n[verse]\n" + PERIOD, encoding="utf-8")
    good = _period_artifacts()
    calls: list = []
    staged_run.run("en", "all", "", 1, ask=_fake_kimi(good, calls), lyrics=lyr, drafts_dir=tmp_path / "d",
                   out_dir=tmp_path / "o", reuse=good)
    assert calls == []                      # every stage reused
    bad = copy.deepcopy(good)
    bad["rhythm"]["lines"][0]["rhythm"] = "2 2 2 8 ~2"   # unstressed 'the' on the downbeat
    calls = []
    log = staged_run.run("en", "part", "", 1, ask=_fake_kimi(good, calls), lyrics=lyr, drafts_dir=tmp_path / "d",
                         out_dir=tmp_path / "o", reuse=bad)
    assert [c[0] for c in calls] == ["rhythm"]           # surface reused again once rhythm is repaired
    assert "PREVIOUS ANSWER FAILED" in calls[0][1] and "on the downbeat" in calls[0][1] and "2 2 2 8 ~2" in calls[0][1]
    assert log["reuse"] == {"plan": 0, "harmony": 0, "skeleton": 0, "rhythm": 1, "surface": 0}


def test_staged_run_cli_rejects_a_missing_lyric_file(tmp_path):
    with pytest.raises(SystemExit):
        staged_run.main(["--lang", "en", "--name", "x", "--lyrics", str(tmp_path / "nope.txt")])


def test_a_line_without_punctuation_stays_open(tmp_path):
    """Regression (final_v3): ending() tested `end_punct in ".!;"`, which is True for "" (no punctuation), so an
    unpunctuated mid-section line counted as closing. EN and RU texts punctuate differently (EN 'a quiet room' /
    RU 'тишина,'), so one melody could not serve both. Nothing at the end of a line = open, as documented."""
    lyr = tmp_path / "p.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow\nThe n+ight is l+ong;\nThe d+oor is sh+ut,\n"
                   "The r+oom is w+arm.\n", encoding="utf-8")
    L = staged.facts(lyr)
    assert [l.end_punct for l in L] == ["", ";", ",", "."]
    assert [staged.ending(L, i) for i in range(4)] == ["stays open", "closes", "stays open", "ends the song"]
