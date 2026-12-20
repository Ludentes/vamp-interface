"""Tests for scripts/music_spec/ace_lyrics.py: lyric files with '+'/'-' marks -> ACE-Step lyric text.

Run: uv run --no-project --with pytest python -I -m pytest tests/music_spec/test_ace_lyrics.py -q
"""
import sys
import unicodedata
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import ace_lyrics as L  # noqa: E402

ACUTE = "\u0301"


@pytest.mark.parametrize("core,mode,want", [
    ("за-м+ок", "plain", "замок"),
    ("за-м+ок", "acute", "замо" + ACUTE + "к"),
    ("з+а-мок", "acute", "за" + ACUTE + "мок"),
    ("+Ум-ка", "acute", "У" + ACUTE + "мка"),
    ("прос-н+ёт-ся", "acute", "проснётся"),          # ё carries its own stress: no acute
    ("прос-н+ёт-ся", "plain", "проснётся"),          # ё is kept, never folded to е
    ("за-м+ок", "lengthen", "замоок"),
    ("+Ум-ка", "lengthen", "УУмка"),
    ("ЗА-М+ОК", "lengthen", "ЗАМООК"),
    ("по-+ют", "acute", "пою" + ACUTE + "т"),
    ("сн+е\u0308г-ом", "acute", "снёгом"),          # decomposed ё is normalised first: no acute on it
    ("м+иг", "acute", "миг"),                        # monosyllable: no mark
    ("на", "acute", "на"),
    ("mu-s+e-um", "acute", "muséum"),                # Latin vowel + U+0301 composes (NFC)
])
def test_mark_word(core, mode, want):
    assert L.mark_word(core, mode) == want


def test_acute_is_one_combining_char_after_the_vowel_and_nfc_stable():
    w = L.mark_word("ог-н+и", "acute")
    assert w == unicodedata.normalize("NFC", w)
    assert w.count(ACUTE) == 1 and w[w.index(ACUTE) - 1] == "и"


def test_errors():
    with pytest.raises(ValueError):
        L.mark_word("за-м+ок", "caps")
    with pytest.raises(ValueError):
        L.mark_word("+за-м+ок", "acute")
    with pytest.raises(ValueError):
        L.mark_word("з+мо-к", "acute")               # "+" not before a vowel


def test_line_keeps_punctuation_and_quotes():
    line = "К+аж-дый м+иг их с+ерд-це бь+ёт-ся: «Я ж+ив», — го-во-р+ят."
    assert L.convert_line(line, "plain") == "Каждый миг их сердце бьётся: «Я жив», - говорят."
    got = L.convert_line(line, "acute")
    assert got == ("Ка" + ACUTE + "ждый миг их се" + ACUTE + "рдце бьётся: «Я жив», - говоря" + ACUTE + "т.")


def test_only_restricts_marking_to_listed_words():
    line = "ст+а-рый з+а-мок на го-р+е,"
    got = L.convert_line(line, "acute", only={"замок"})
    assert got == "старый за" + ACUTE + "мок на горе,"
    # ё/е folding and case in the selector
    got = L.convert_line("+ут-ром прос-н+ёт-ся", "lengthen", only={"ПРОСНЕТСЯ"})
    assert got == "утром проснёётся"


def test_whole_file_layout():
    text = ("# comment\nlang: ru\n[verse]\nВ т+ём-ных з+а-лах\n\n[chorus]\nЗа-жи-г+ай ло-к+а-ци-и\n")
    assert L.to_ace_lyrics(text, "plain") == "[verse]\nВ тёмных залах\n\n[chorus]\nЗажигай локации"


def test_plain_matches_run_generation_cleaning_on_the_real_lyric_files():
    """mode='plain' must give the same text the AAS/pauses runs fed ACE (run_generation.umka_lyrics)."""
    for lang in ("ru", "en"):
        p = REPO / f"data/song_spec/lyrics/umka.v2.{lang}.txt"
        if not p.exists():
            pytest.skip("lyric file missing")
        ours = L.load_ace_lyrics(p, "plain")
        ref = []
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip() or l.startswith(("#", "lang:")):
                continue
            if l.startswith("["):
                if ref:
                    ref.append("")
                ref.append(l.strip())
                continue
            ref.append(l.replace("+", "").replace("-", "").replace(" — ", " - ").strip())
        assert ours == "\n".join(ref)


def test_only_edge_cases():
    line = "ст+а-рый з+а-мок"
    assert L.convert_line(line, "acute", only=set()) == "старый замок"      # empty selection marks nothing
    assert L.convert_line(line, "acute", only={"за" + ACUTE + "мок"}) == "старый за" + ACUTE + "мок"
    with pytest.raises(TypeError):
        L.convert_line(line, "acute", only="замок")


def test_regex_miss_still_drops_hyphens():
    assert L.convert_line("Ум-ка…Ум-ка до\u2019-ма", "plain") == "Умка…Умка до\u2019ма"


@pytest.mark.parametrize("name", ["umka.v2", "umka.v3", "umka.v3b", "umka"])
@pytest.mark.parametrize("lang", ["ru", "en"])
def test_all_modes_run_on_real_files(name, lang):
    p = REPO / f"data/song_spec/lyrics/{name}.{lang}.txt"
    if not p.exists():
        pytest.skip(f"{p.name} missing")
    for mode in L.MODES:
        out = L.load_ace_lyrics(p, mode)
        assert "+" not in out and "-" not in out.replace(" - ", "")
