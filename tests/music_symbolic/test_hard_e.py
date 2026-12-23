"""Borrowed words said with a hard consonant before 'е' (флешка = [флэшка]): sung and sent to ACE that way, spelled
normally everywhere else. Kirill's listening, 2026-12-23."""
from types import SimpleNamespace as NS

import pytest

from scripts.music_spec import ace_lyrics
from scripts.music_symbolic import stress

DICT = """symbols:
- {symbol: ru/e, type: vowel}
- {symbol: ru/x, type: vowel}
- {symbol: ru/f, type: fricative}
- {symbol: ru/l, type: liquid}
- {symbol: ru/ly, type: liquid}
- {symbol: ru/sh, type: fricative}
- {symbol: ru/ky, type: stop}
replacements:
- {from: f, to: ru/f}
- {from: l, to: ru/l}
- {from: ll, to: ru/ly}
- {from: je, to: ru/e}
- {from: ee, to: ru/e}
- {from: i, to: ru/x}
- {from: sh, to: ru/sh}
- {from: kk, to: ru/ky}
"""


def _plan(tmp_path, text, sylls, raw, vowels):
    p = tmp_path / "dsdict-ru.yaml"
    p.write_text(DICT, encoding="utf-8")
    w = NS(index=0, text=text, marked=text, syllables=sylls, stress=0, notes=[0])
    eff = {0: stress.map_symbols(raw, stress.load_replacements(p))}
    return stress.plan_overrides(NS(words=[w], lang="ru"), {text: {"phonemes": raw, "vowels": vowels}}, eff, p)


@pytest.mark.parametrize("raw", [["f", "ll", "je", "sh", "kk", "i"], ["f", "ll", "i", "sh", "kk", "i"]])
def test_the_singer_gets_a_hard_l_whatever_the_g2p_stressed(tmp_path, raw):
    plan = _plan(tmp_path, "флешки", ["флеш", "ки"], raw, [False, False, True, False, False, True])
    assert plan["hints"] == {0: "ru/f ru/l ru/e ru/sh ru/ky ru/x"}


def test_other_words_keep_their_soft_consonant(tmp_path):
    raw = ["sh", "ll", "je", "f", "i"]
    plan = _plan(tmp_path, "шлейфы", ["шлей", "фы"], raw, [False, False, True, False, True])
    assert plan["hints"] == {}


@pytest.mark.parametrize("mode,want", [("acute", "Но́шу на флэ́шке, флэ́шки"), ("plain", "Ношу на флэшке, флэшки")])
def test_ace_reads_the_respelled_word(mode, want):
    assert ace_lyrics.convert_line("Н+о-шу на фл+еш-ке, фл+еш-ки", mode) == want


def test_ace_words_that_only_look_similar_stay():
    assert ace_lyrics.convert_line("сп+еш-ки, план-ш+е-те", "plain") == "спешки, планшете"


@pytest.mark.parametrize("word,read,want", [("a", ["en/a"], "en/ah"), ("'em", ["en/eh", "en/m"], "en/ah en/m")])
def test_the_singer_is_told_how_to_say_small_english_words(tmp_path, word, read, want):
    """The engine takes the bare lyric "a" for its own phoneme en/a (2026-12-23, English jazz)."""
    p = tmp_path / "dsdict-en.yaml"
    p.write_text("symbols:\n" + "".join(f"- {{symbol: en/{x}, type: {t}}}\n" for x, t in
                 (("a", "vowel"), ("ah", "vowel"), ("eh", "vowel"), ("m", "nasal"))) + "replacements:\n", encoding="utf-8")
    w = NS(index=0, text=word, marked=word, syllables=[word], stress=None, notes=[0])
    assert stress.plan_overrides(NS(words=[w], lang="en"), {}, {0: read}, p)["hints"] == {0: want}
