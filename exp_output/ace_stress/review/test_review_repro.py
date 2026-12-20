"""Reproduction tests from the ace_lyrics review (2026-12-20). Each asserts the behaviour the reviewer expects;
the ones marked FAILS-NOW fail against scripts/music_spec/ace_lyrics.py as written.
Run: cd repo && uv run --no-project --with pytest python -I -m pytest exp_output/ace_stress/review/test_review_repro.py -q
"""
import sys, unicodedata
from pathlib import Path
import pytest
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_spec import ace_lyrics as L

ACUTE = "\u0301"


def test_only_empty_set_marks_nothing():  # FAILS-NOW: `if only` treats set() as "no filter"
    assert L.convert_line("за-м+ок го-р+е", "acute", only=set()) == "замок горе"


@pytest.mark.parametrize("line,want", [   # FAILS-NOW: regex miss -> fallback strips '+' but keeps '-'
    ("Ум-ка…Ум-ка", "Умка…Умка"),
    ("до’-ма", "до’ма"),   # parent: the hyphen must go; keeping the typographic apostrophe is fine
    ("сло-во/де-ло", "слово/дело"),
])
def test_unmatched_tokens_still_lose_syllable_hyphens(line, want):
    assert L.convert_line(line, "plain") == want


def test_nfd_input_yo_gets_no_acute():  # FAILS-NOW: core is not NFC-normalised before indexing
    core = unicodedata.normalize("NFD", "прос-н+ёт-ся")
    assert L.mark_word(core, "acute") == "проснётся"


def test_only_selector_ignores_acute_in_selector():  # FAILS-NOW: _key does not drop U+0301
    assert L.convert_line("за-м+ок", "acute", only={"замо" + ACUTE + "к"}) == "замо" + ACUTE + "к"


def test_only_rejects_bare_string():  # FAILS-NOW: a str is iterated as characters -> silent no-op
    with pytest.raises((TypeError, ValueError)):
        L.convert_line("за-м+ок", "acute", only="замок")


@pytest.mark.parametrize("name", ["umka.v3.ru.txt", "umka.v3.en.txt", "umka.v3b.ru.txt", "umka.v3b.en.txt"])
def test_v3_files_plain_parity_and_all_modes_run(name):  # PASSES: coverage gap in the shipped tests
    p = REPO / "data/song_spec/lyrics" / name
    t = p.read_text(encoding="utf-8")
    ref = []
    for l in t.splitlines():
        if not l.strip() or l.startswith(("#", "lang:")):
            continue
        if l.startswith("["):
            if ref: ref.append("")
            ref.append(l.strip()); continue
        ref.append(l.replace("+", "").replace("-", "").replace(" — ", " - ").strip())
    assert L.to_ace_lyrics(t, "plain") == "\n".join(ref)
    for m in L.MODES:
        L.to_ace_lyrics(t, m)
