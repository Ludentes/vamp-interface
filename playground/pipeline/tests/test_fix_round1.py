"""Review round 1. The new song's drafts are read, never written; nothing here depends on their words."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from playground.pipeline.export import ExportError, _checks, _chords, _write_stem, export_song, export_variant
from playground.pipeline.run_record import parse_step, write_run
from playground.pipeline.variants import VariantError, arrivals, check_same_except, lead_spec, with_dominant
from scripts.music_spec.spec import parse_chord
from scripts.music_symbolic.score import build_song

REPO = Path(__file__).resolve().parents[3]
NEW = REPO / "exp_output/fundamentals_acceptance/jazz_rewrite"
V2, SQUARE = NEW / "jazz_ru_v2.lead", NEW / "jazz_ru_v2_square.lead"
HEAD = "meter: 4/4\nkey: C\nbpm: 100\nlyrics: data/song_spec/lyrics/umka_jazz.ru.txt\nstyle: jazz_standard\n% a\n"
L = {"en": "x", "ru": "x"}


def lead(chords: str, key: str = "C") -> str:
    return HEAD.replace("key: C", f"key: {key}") + f"chords: {chords}\n" + "~:8 " * len(chords.split("|")) + "\n"


# ---- variants ----

def test_iv_before_a_minor_sixth_home_is_m7():
    assert "chords: Am7b5 | Cm7 | Gm6" in with_dominant(lead("Am7b5 | D7 | Gm6", "Gm"), "IV")


def test_iv_before_a_major_sixth_home_is_maj7():
    assert "chords: Dm7 | Fmaj7 | C6" in with_dominant(lead("Dm7 | G7 | C6"), "IV")


@pytest.mark.parametrize("to,want", [("I", "Cmaj7 | Cmaj7 | Cmaj7"), ("IV", "Fmaj7 | Fmaj7 | Cmaj7")])
def test_the_whole_run_of_a_dominant_is_replaced(to, want):
    out = with_dominant(lead("G7 | G7 | Cmaj7"), to)
    assert want in out and arrivals(out) == []


def test_a_variant_that_still_has_a_dominant_before_home_is_refused():
    with pytest.raises(VariantError, match="still"):
        with_dominant(lead("G7 | Db7 | Cmaj7"), "I")


def test_across_a_key_change_the_dominant_must_point_at_home():
    two = lead("F7", "Bb") + "% b\nkey: Gm\nchords: Gm7\n~:8\n"
    assert arrivals(two) == []
    assert [a.before for a in arrivals(two.replace("chords: F7", "chords: D7"))] == ["D7"]


def test_repeated_passes_that_disagree_are_refused():
    text = lead("Cmaj7 | G7") + "repeat: a\n% b\nchords: Am7\n~:8\n"   # G7 goes home once, to vi once
    with pytest.raises(VariantError, match="repeat"):
        arrivals(text)


@pytest.mark.parametrize("field", ["chords", "rhythm"])
def test_an_identical_draft_is_no_variant(field):
    text = V2.read_text(encoding="utf-8")
    with pytest.raises(VariantError, match="identical"):
        check_same_except(text, text, field)


def test_the_new_songs_square_draft_differs_in_rhythm_only():
    check_same_except(V2.read_text(encoding="utf-8"), SQUARE.read_text(encoding="utf-8"), "rhythm")


@pytest.mark.parametrize("to", ["IV", "I"])
def test_the_new_song_has_no_pull_left_in_either_dominant_variant(to):
    text = V2.read_text(encoding="utf-8")
    out = with_dominant(text, to)
    assert arrivals(text) and arrivals(out) == []
    if to == "IV":
        new = [c.symbol for c, old in zip(lead_spec(out).chords, lead_spec(text).chords) if c.symbol != old.symbol]
        assert set(new) == {"Cm7", "Ebmaj7"}


# ---- exporter, on the new song ----

def make_build(draft: Path, into: Path) -> Path:
    """The score stage for real (chords, sung line), silent stems of the song's length instead of audio."""
    subprocess.run([sys.executable, "-m", "scripts.music_symbolic.build", str(draft.with_suffix(".abc")), "--out",
                    str(into), "--transpose", "-3", "--tempo", "flat", "--to", "score"], cwd=REPO, check=True,
                   capture_output=True)
    score = json.loads((into / "logs/score.json").read_text())
    seconds = score["form"]["song_quarters"] * 60 / int(score["bpm"]) + 1
    (into / "final/stems").mkdir(parents=True, exist_ok=True)
    for part in ("piano", "drums", "vocal"):
        sf.write(into / f"final/stems/{draft.stem}_{part}.flac", np.zeros((int(seconds * 8000), 2)), 8000)
    return into


@pytest.fixture(scope="module")
def new_song(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("new")
    from scripts.music_spec.compose import build
    iv_lead = tmp / "v2_iv.lead"
    iv_lead.write_text(with_dominant(V2.read_text(encoding="utf-8"), "IV"), encoding="utf-8")
    drafts = {}
    for name, src in (("original", V2), ("square", SQUARE), ("dominant-iv", iv_lead)):
        copy = tmp / f"{name}.lead"
        copy.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        abc, side = build(copy.read_text(encoding="utf-8"))
        copy.with_suffix(".abc").write_text(abc, encoding="utf-8")
        copy.with_suffix(".lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
        drafts[name] = copy
    out = tmp / "song"
    variants = {name: export_variant(make_build(path, tmp / f"build-{name}"), path, out, name, L,
                                     {} if name == "original" else {"decision": name},
                                     original_lead=drafts["original"])
                for name, path in drafts.items()}
    return out, variants


def titled(folder: Path) -> Path:
    run = folder / "run.json"
    run.write_text(json.dumps({"song": {"title": {"en": "T", "ru": "П"}}, "steps": []}))
    return run


def marked(variant, role):
    return [c for c in variant["chords"] if c.get("arrival", {}).get("role") == role]


def test_arrivals_carry_their_own_key_and_numeral(new_song):
    _, v = new_song
    original, iv = v["original"], v["dominant-iv"]
    approach = marked(original, "approach")
    assert approach and all(c["arrival"]["roman"] == "V7" for c in approach)
    crossing = [c for c in approach if c["roman"] != "V7"]       # read in the bridge's key, arriving in A's
    assert crossing and all(c["arrival"]["key"] != "G" for c in crossing)
    assert [c["onset_q"] for c in marked(iv, "approach")] == [c["onset_q"] for c in approach]
    assert {c["arrival"]["roman"] for c in marked(iv, "approach")} == {"iv7", "IVmaj7"}
    prepare = marked(iv, "prepare")
    assert prepare and all(c["arrival"]["roman"].startswith("ii") for c in prepare)
    assert len(marked(iv, "home")) == len(approach)


def test_chords_have_a_plain_label(new_song):
    _, v = new_song
    seen = {(c["function"], c["plain"]["en"]) for c in v["original"]["chords"]}
    assert {("T", "home"), ("D", "pull home"), ("D", "pull elsewhere"), ("S", "away")} <= seen
    assert all(set(c["plain"]) == {"en", "ru"} for c in v["original"]["chords"])


def test_rubs_say_whether_the_original_has_them(new_song):
    _, v = new_song
    assert all(c["new"] is False for c in v["original"]["checks"])
    assert all(isinstance(c["new"], bool) for x in v.values() for c in x["checks"])


def test_a_changed_variant_needs_the_original(new_song, tmp_path):
    with pytest.raises(ExportError, match="original_lead"):
        export_variant(tmp_path, V2, tmp_path, "x", L, {"decision": "dominant"})


def test_only_the_listed_variants_share_a_band(new_song):
    out, v = new_song
    path = export_song("t", list(v.values()), [], out, ["original", "square"], run=titled(out))
    got = {x["id"]: x["stems"]["band"]["file"] for x in json.loads(path.read_text())["variants"]}
    assert got == {"original": "original_band.m4a", "square": "original_band.m4a",
                   "dominant-iv": "dominant-iv_band.m4a"}
    assert (out / "dominant-iv_band.m4a").is_file() and not (out / "square_band.m4a").exists()


def test_a_band_cannot_be_shared_across_different_chords(new_song):
    out, v = new_song
    (out / "square_band.m4a").write_bytes(b"x")
    with pytest.raises(ExportError, match="chords"):
        export_song("t", list(v.values()), [], out, ["original", "dominant-iv"], run=titled(out))
    assert (out / "dominant-iv_band.m4a").is_file() and (out / "square_band.m4a").is_file()
    with pytest.raises(ExportError, match="nobody"):
        export_song("t", list(v.values()), [], out, ["original", "nobody"], run=titled(out))


# ---- checks ----

def built_new():
    draft = lead_spec(V2.read_text(encoding="utf-8"))
    return build_song(draft, transpose=-3).spec


def test_gates_are_plain_sentences(monkeypatch):
    import playground.pipeline.export as ex
    monkeypatch.setattr(ex, "gates", lambda spec: {"G3_key": "only 3% of q17 in F", "G9_new": "tech q3", "G1_lyrics": None})
    got = ex._checks(built_new(), built_new())
    gate = [c for c in got if "rubs" not in c["en"]]
    assert len(gate) == 2 and all(c["new"] is False for c in gate)
    assert not any(re.search(r"q\d|G\d", c["en"] + c["ru"]) for c in gate)


def test_a_new_rub_is_marked_new():
    original, changed = built_new(), built_new()
    note = next(n for n in changed.notes if n.dur >= 1)
    chord = changed.chord_at(note.onset)
    below = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"][(note.pitch - 1) % 12]
    changed.chords[changed.chords.index(chord)] = parse_chord(chord.time, below)
    assert any(c["new"] and below in c["en"] for c in _checks(changed, original))
    assert not any(c["new"] for c in _checks(original, original))


def test_clipping_stems_are_refused(tmp_path):
    for name in ("a", "b"):
        sf.write(tmp_path / f"{name}.wav", np.full((8000, 2), 0.7), 8000)
    with pytest.raises(ExportError, match="clip"):
        _write_stem([tmp_path / "a.wav", tmp_path / "b.wav"], tmp_path / "s.m4a", 0.5)


# ---- run record ----

def test_the_songwriters_step_files_are_parsed():
    files = sorted((NEW / "steps").glob("*.md"))
    assert files
    for f in files:
        text, step = f.read_text(encoding="utf-8"), parse_step(f.read_text(encoding="utf-8"))
        assert step["title"]["en"] and not step["title"]["en"].startswith("Step")
        assert step["chosen"]["en"] and "**Why" not in step["chosen"]["en"] and "**Alternatives" not in step["chosen"]["en"]
        if "**Why" in text:
            assert step["why"]["en"]
        if "**Alternative" in text and re.search(r"^\*\*Alternatives?[^\n]*\*\*\s*\n(- |\|)", text, re.M):
            assert step["alternatives"] and all(a["what"]["en"] for a in step["alternatives"])
        if "**What the alternative changes" in text:
            assert step["sound"]["en"]


BOLD = ("# Step: rhythm\n\n**Chosen.** Slip.\nAnd snap.\n\n**Alternatives**\n- Square (saved: `x.lead`). It marches.\n"
        "- Held chord: more hypnotic. Rejected: too close,\n  and dull.\n\n**Why this one.** It leans.\n\n"
        "**What the alternative changes in the sound.** It marches.\n")


def test_bold_sections():
    step = parse_step(BOLD)
    assert step["title"]["en"] == "Rhythm"
    assert step["chosen"]["en"] == "Slip. And snap." and step["why"]["en"] == "It leans."
    assert step["sound"]["en"] == "It marches."
    assert [a["what"]["en"] for a in step["alternatives"]] == ["Square (saved: `x.lead`)", "Held chord"]
    assert step["alternatives"][1]["effect"]["en"] == "more hypnotic. Rejected: too close, and dull."


def test_a_step_without_why_is_refused_and_no_russian_is_warned(tmp_path):
    (tmp_path / "1_a.md").write_text("# A\n\n**Chosen.** x\n")
    with pytest.raises(ValueError, match="1_a.md"):
        write_run(tmp_path, {}, tmp_path, {})
    (tmp_path / "1_a.md").write_text("# A\n\n**Chosen.** x\n\n**Why.** y\n")
    with pytest.warns(UserWarning, match="Russian"):
        write_run(tmp_path, {}, tmp_path, {})


def test_steps_are_ordered_by_number(tmp_path):
    for n in (10, 2, 1):
        (tmp_path / f"{n}_s{n}.md").write_text(f"# S\n\n**Chosen.** x\n\n**Why.** y\n\n**Why (ru).** y\n")
    run = json.loads(write_run(tmp_path / "r", {}, tmp_path, {}).read_text())
    assert [s["id"] for s in run["steps"]] == ["s1", "s2", "s10"]


def test_a_key_change_does_not_raise_a_false_alarm():
    spec = built_new()
    assert not any("disagree" in c["en"] for c in _checks(spec, spec))


# ---- round 2 ----

def rows(text: str, original: str | None = None):
    built = lead_spec(text)
    return _chords(built, lead_spec(original) if original else built)


def pulls(chords):
    return [(c["symbol"], c["plain"]["en"]) for c in chords if c["function"] == "D"]


def test_a_dominant_says_whether_it_pulls_home_or_elsewhere():
    got = rows(lead("A7 | Dm7 | G7 | Cmaj7 | G7"))
    assert pulls(got) == [("A7", "pull elsewhere"), ("G7", "pull home"), ("G7", "pull")]   # last: nowhere
    assert got[2]["plain"] == {"en": "pull home", "ru": "тянет домой"}
    assert got[0]["plain"] == {"en": "pull elsewhere", "ru": "тянет в сторону"}


def test_the_home_dominant_that_home_does_not_follow_pulls_without_getting_there():
    got = rows(lead("G7 | Am7 | A7 | Dm7 G7 | Cmaj7"))
    assert pulls(got) == [("G7", "pull"), ("A7", "pull elsewhere"), ("G7", "pull home")]
    assert got[0]["plain"] == {"en": "pull", "ru": "тянет"}


def test_a_held_dominant_pulls_home_on_every_chord_of_the_run():
    assert pulls(rows(lead("G7 | G7 | Cmaj7"))) == [("G7", "pull home"), ("G7", "pull home")]


def test_across_a_key_change_the_pull_is_judged_in_the_arrivals_key():
    two = lead("Bbmaj7 | D7", "Bb") + "% b\nkey: Gm\nchords: Gm7\n~:8\n"
    assert pulls(rows(two)) == [("D7", "pull home")]


@pytest.mark.parametrize("to", ["IV", "I"])
def test_the_new_songs_dominant_variants_have_no_pull_home(to):
    text = V2.read_text(encoding="utf-8")
    assert any(p == "pull home" for _, p in pulls(rows(text)))
    assert "pull home" not in {p for _, p in pulls(rows(with_dominant(text, to), text))}


@pytest.mark.parametrize("to", [None, "IV"])
def test_every_chord_of_a_held_dominant_and_its_ii_are_marked(to):
    text = lead("Dm7 | G7 | G7 | Cmaj7")
    got = rows(with_dominant(text, to), text) if to else rows(text)
    assert [c.get("arrival", {}).get("role") for c in got] == ["prepare", "approach", "approach", "home"]


@pytest.mark.parametrize("title", [None, "T", {"en": "T"}, {"en": "T", "ru": " "}])
def test_a_song_without_a_title_in_both_languages_is_refused(tmp_path, title):
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"song": {} if title is None else {"title": title}, "steps": []}))
    with pytest.raises(ExportError, match="title"):
        export_song("t", [{}], [], tmp_path, None, run=run)


def test_the_title_comes_from_the_run_record(new_song, tmp_path):
    out, v = new_song
    run = write_run(tmp_path, {"title": {"en": "T", "ru": "П"}}, tmp_path, {})
    path = export_song("t", [v["original"]], [], out, None, run=run)
    assert json.loads(path.read_text())["title"] == {"en": "T", "ru": "П"}


# ---- round 3 (page review) ----

def test_a_second_inversion_tonic_is_not_home():
    text = lead("G7 | C/G | Am7")
    assert arrivals(text) == []
    assert pulls(rows(text)) == [("G7", "pull")]
    with pytest.raises(VariantError, match="no dominant"):
        with_dominant(text, "IV")


def test_a_six_four_is_looked_past_to_the_home_after_it():
    text = lead("Dm7 | G7 | C/G | C")
    assert [(a.before, a.home) for a in arrivals(text)] == [("G7", "C")]
    assert pulls(rows(text)) == [("G7", "pull home")]
    out = with_dominant(text, "I")
    assert "chords: Dm7 | C | C/G | C" in out and arrivals(out) == []
    assert [c.get("arrival", {}).get("role") for c in rows(text)] == ["prepare", "approach", None, "home"]


def test_a_blues_tonic_seventh_is_home():
    blues = lead("G7 | C7 | Fmaj7").replace("jazz_standard", "blues")
    assert pulls(rows(blues))[0] == ("G7", "pull home")


def test_a_chord_another_chords_dominant_lands_on_is_a_stop():
    got = rows(lead("Em7 | D7 | Gmaj7 | B7 | Em7 | Gmaj7", "Em"))
    assert got[2]["plain"] == {"en": "stop", "ru": "остановка"}
    assert got[5]["plain"]["en"] == "colour"            # no dominant before it


def test_the_ii_of_the_key_to_come_is_away():
    two = lead("Gmaj7 | F#m7b5 | B7", "G") + "% b\nkey: Em\nchords: Em7\n~:8\n"
    assert [c["plain"]["en"] for c in rows(two)] == ["home", "away", "pull home", "home"]
