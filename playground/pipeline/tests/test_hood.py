"""The "Under the hood" pages: every number they say, against the exported data, and that against the number guide."""
import json
import re

import pytest

from playground.pipeline import export_hood as hood
from playground.pipeline.export import resolve

PAGES = ["start", "words"]
SPACES = "[\u00a0\u202f ]"


def page(name):
    return hood.read(hood.OUT / f"{name}.json")


def data(name):
    return hood.read(hood.OUT / f"{name}.data.json")


def texts(node):
    if isinstance(node, dict):
        if {"en", "ru"} <= set(node):
            yield node
        for value in node.values():
            yield from texts(value)
    elif isinstance(node, list):
        for value in node:
            yield from texts(value)


def said(text, lang):
    """The numbers a sentence says in digits; note names (G4) and the models' names are not numbers."""
    text = re.sub(r"\b(?:Qwen3|ACE-Step 1\.5|[A-G]#?4)", "", text).replace("100\u00a0%", "")       # 100 %: a whole, not a measurement
    text = re.sub(rf"(?<=\d){SPACES}(?=\d{{3}})", "", text) if lang == "ru" else re.sub(r"(?<=\d),(?=\d{3})", "", text)
    clocks = [60 * int(m) + int(s) for m, s in re.findall(r"(\d+):(\d\d)", text)]
    text = re.sub(r"\d+:\d\d", "", text)
    return clocks, [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", text)]


@pytest.mark.parametrize("name", PAGES)
def test_claims_resolve(name):
    claims = [c for t in texts(page(name)) for c in t.get("claims", [])]
    assert claims
    for claim in claims:
        assert resolve(data(name), claim["from"]) == claim["value"], claim


@pytest.mark.parametrize("lang", ["en", "ru"])
@pytest.mark.parametrize("name", PAGES)
def test_every_number_in_a_sentence_is_claimed(name, lang):
    for text in texts(page(name)):
        clocks, numbers = said(text[lang], lang)
        values = [c["value"] for c in text.get("claims", []) if isinstance(c["value"], (int, float))]
        assert not set(numbers) - set(map(float, values)), text[lang]
        word = int(data("start")["word_s"][0])
        assert all(c == word for c in clocks), text[lang]


@pytest.mark.parametrize("name", PAGES)
def test_both_languages_say_the_same_numbers(name):
    for text in texts(page(name)):
        if text["ru"]:                       # the translation of the lyrics is for the English page alone
            assert [sorted(x) for x in said(text["en"], "en")] == [sorted(x) for x in said(text["ru"], "ru")], text["en"]


def test_the_songs_and_switches_are_still_what_the_number_guide_measured():
    # `songs` itself refuses numbers that differ from the guide's table.
    shown = data("words")
    assert shown["songs"] == hood.songs()
    assert shown["strength"] == hood.strength()
    assert shown["heads"]["off"] == hood.switched_off()
    assert shown["strength"]["C"] >= shown["strength"]["B"], "the control must be at least as strong"


def test_what_the_sentences_say_about_clicks_rhythm_the_sink_and_the_take():
    shown = data("words")
    assert shown["clicks"] == hood.clicks() and shown["rhythm"] == hood.rhythm()
    assert abs(shown["rhythm"]["A"] - shown["rhythm"]["B"]) <= 3, "the rhythm is as close as before"
    saved = hood.read(hood.GUIDE / "chiA_s6/heads.json")["heads"]
    favourites = [(h["layer"], h["head"]) for h in saved if h["stare_token"] == shown["heads"]["stare"]["token"]]
    assert shown["heads"]["stare"]["heads"] == len(favourites)
    assert shown["heads"]["stare"]["reading"] == len(set(favourites) & set(hood.READING))
    heard = hood.of_eight("base", "intelligibility", "word_recall")
    assert heard[hood.SEED - 1] == max(heard), "A is the clearest of its eight"
    assert f"For {len(favourites)} of the {len(saved)}" in hood.CHAPTER.read_text(encoding="utf-8")
    assert f"({shown['clicks']['A']:g} → {shown['clicks']['B']:g}," in (hood.CHAPTER.parent / "findings.md").read_text(encoding="utf-8")


def test_the_committed_data_is_what_the_trace_gives():
    if not (hood.GUIDE / "chiA_s6/trace.pt").is_file():
        pytest.skip("no trace here (not in git)")
    pytest.importorskip("torch")
    assert {name: data(name) for name in PAGES} == json.loads(json.dumps({k: v for k, v in hood.numbers().items()}))


def test_the_control_shares_no_head_with_the_reading_seven():
    off = data("words")["heads"]["off"]
    assert len(off["B"]) == len(off["C"]) == data("words")["heads"]["off_count"]
    assert not {tuple(h) for h in off["B"]} & {tuple(h) for h in off["C"]}


def test_the_map_is_the_guides_and_the_seven_are_its_darkest():
    heads = data("words")["heads"]
    saved = hood.read(hood.GUIDE / "chiA_s6/heads.json")["heads"]
    assert heads["total"] == len(saved) == heads["layers"] * heads["per_layer"] == len(heads["looks"])
    for h in saved:
        assert heads["share"][h["layer"]][h["head"]] == round(h["on"] * 100, 1)
    ranked = sorted(((v, [layer, i]) for layer, row in enumerate(heads["share"]) for i, v in enumerate(row)), reverse=True)
    assert sorted(h for _, h in ranked[:7]) == heads["off"]["B"]


def test_a_reading_head_looks_at_the_word_only_while_it_is_sung():
    heads = data("words")["heads"]
    for layer, head in heads["off"]["B"]:
        look = heads["looks"][layer * heads["per_layer"] + head]
        assert look["now"] > 5 * look["other"], (layer, head, look)
        assert all(str(i) in heads["tokens"] for i, _ in look["top"])


def test_the_size_limits_hold():
    for name in PAGES:
        assert (hood.OUT / f"{name}.data.json").stat().st_size <= 200_000
    sounds = [hood.OUT / v["file"] for v in data("words")["versions"]]
    if not all(p.is_file() for p in sounds):
        pytest.skip("no sound here: run export_hood")
    assert sum(p.stat().st_size for p in sounds) <= 4_000_000


def test_the_guide_and_the_measurements_cannot_drift_apart(monkeypatch, tmp_path):
    changed = tmp_path / "generator.md"
    changed.write_text(hood.CHAPTER.read_text(encoding="utf-8").replace("| Russian jazz | 94 %", "| Russian jazz | 95 %"),
                       encoding="utf-8")
    monkeypatch.setattr(hood, "CHAPTER", changed)
    with pytest.raises(hood.HoodError, match="Russian jazz"):
        hood.songs()


def test_numbers_are_read_out_of_sentences_in_both_languages():
    assert said("At 0:04 it is 48,000 of G4, 6.5 and 100\u00a0%", "en") == ([4], [48000, 6.5])
    assert said("На 0:04 это 48 000 и 6,5 (Qwen3)", "ru") == ([4], [48000, 6.5])
