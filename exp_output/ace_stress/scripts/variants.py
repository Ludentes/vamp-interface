"""Text-marking variants of a stress-marked lyric for the ACE stress test.

Input is our lyric-file format (scripts/music_spec/lyrics.py): '-' splits syllables, '+' precedes the stressed vowel,
a monosyllable without '+' is a function word. Every variant is a pure function of one marked line.

Variants (polysyllabic words only; monosyllables are written plain everywhere):
  plain       marks removed, ё kept
  plain_e     marks removed, ё -> е
  acute       U+0301 after the stressed vowel (not on ё, which is always stressed)
  caps        stressed syllable upper-case (замОК)
  plus        our '+' mark kept as is (за-м+ок -> зам+ок)
  lengthen    stressed vowel doubled (замоок)
  hyphen      syllables split with '-', no stress mark
  respell     RU: unstressed о -> а, unstressed е/я -> и (after a consonant), -тся/-ться -> -ца
  latin_acute RU: simple romanisation with an acute on the stressed vowel (zamók)
  latin_plain RU: the same romanisation without the acute (zamok), to separate script from mark
"""
from __future__ import annotations

import re
import unicodedata

ACUTE = "\u0301"
RU_VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"
EN_VOWELS = "aeiouyAEIOUY"
VOWELS = RU_VOWELS + EN_VOWELS
WORD = re.compile(r"^([^\w+]*)([\w+\-]+?)([^\w+]*)$", re.UNICODE)

TRANSLIT = {"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "zh", "з": "z", "и": "i",
            "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
            "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ы": "y", "ь": "",
            "э": "e", "ю": "yu", "я": "ya"}


def parse_word(core: str) -> tuple[list[str], int | None]:
    """'за-м+ок' -> (['за', 'мок'], 1). Stress index None when the word carries no '+'."""
    sylls = core.split("-")
    stress = None
    for i, s in enumerate(sylls):
        if "+" in s:
            stress = i
    return [s.replace("+", "") for s in sylls], stress


def _stressed_vowel_pos(syl_marked: str) -> int:
    """Index (in the unmarked syllable) of the vowel right after '+'."""
    return syl_marked.index("+")


def _is_cyr(s: str) -> bool:
    return any("а" <= c.lower() <= "я" or c.lower() == "ё" for c in s)


def mark_word(core: str, variant: str) -> str:
    sylls_marked = core.split("-")
    sylls, stress = parse_word(core)
    plain = "".join(sylls)
    if variant == "hyphen":
        return "-".join(sylls)
    if stress is None or len(sylls) == 1:
        out = plain
        if variant == "plain_e":
            out = out.replace("ё", "е").replace("Ё", "Е")
        if variant in ("latin_acute", "latin_plain"):
            out = translit(out)
        return out
    vpos = _stressed_vowel_pos(sylls_marked[stress])
    pre = "".join(sylls[:stress])
    syl = sylls[stress]
    post = "".join(sylls[stress + 1:])
    v = syl[vpos]
    if variant == "plain":
        return plain
    if variant == "plain_e":
        return plain.replace("ё", "е").replace("Ё", "Е")
    if variant == "acute":
        if v in "ёЁ":
            return plain
        return unicodedata.normalize("NFC", pre + syl[:vpos + 1] + ACUTE + syl[vpos + 1:] + post)
    if variant == "caps":
        return pre + syl.upper() + post
    if variant == "plus":
        return pre + syl[:vpos] + "+" + syl[vpos:] + post
    if variant == "lengthen":
        return pre + syl[:vpos + 1] + v.lower() + syl[vpos + 1:] + post
    if variant == "respell":
        return respell(sylls, stress, vpos)
    if variant == "latin_acute":
        return latin_acute(sylls, stress, vpos)
    if variant == "latin_plain":
        return translit(plain)
    raise ValueError(variant)


def respell(sylls: list[str], stress: int, vpos: int) -> str:
    """Write the unstressed vowels as sung in standard Moscow pronunciation (akanye / ikanye, simplified)."""
    out = []
    flat = "".join(sylls)
    sidx = sum(len(s) for s in sylls[:stress]) + vpos
    m = re.search(r"ть?ся$", flat)
    tail = ""
    if m and m.start() > sidx:
        flat, tail = flat[:m.start()], "ца"
    for i, c in enumerate(flat):
        lc = c.lower()
        prev = flat[i - 1].lower() if i else ""
        if i != sidx and lc == "о":
            c = "а" if c.islower() else "А"
        elif i != sidx and lc in "ея" and i > 0 and prev not in RU_VOWELS.lower() + "ьъ":
            c = "и" if c.islower() else "И"
        out.append(c)
    return "".join(out) + tail


def translit(s: str) -> str:
    return "".join((TRANSLIT.get(c.lower(), c.lower()).capitalize() if c.isupper() else TRANSLIT.get(c, c)) for c in s)


def latin_acute(sylls: list[str], stress: int, vpos: int) -> str:
    flat = "".join(sylls)
    sidx = sum(len(s) for s in sylls[:stress]) + vpos
    out = []
    for i, c in enumerate(flat):
        t = translit(c)
        if i == sidx:
            # put the acute on the last vowel letter of the romanised vowel (ё -> yó, я -> yá)
            j = max(k for k, ch in enumerate(t) if ch.lower() in "aeiouy")
            t = t[:j + 1] + ACUTE + t[j + 1:]
        out.append(t)
    return unicodedata.normalize("NFC", "".join(out))


def convert_line(line: str, variant: str) -> str:
    if line.strip().startswith("[") or not line.strip():
        return line.strip()
    toks = []
    for tok in line.split():
        m = WORD.match(tok)
        if not m or not any(ch in VOWELS for ch in m.group(2)):
            t = tok.replace("+", "")
            toks.append(translit(t) if variant in ("latin_acute", "latin_plain") else t)
            continue
        a, core, b = m.groups()
        toks.append(a + mark_word(core, variant) + b)
    return " ".join(toks)


def convert(text: str, variant: str) -> str:
    return "\n".join(convert_line(l, variant) for l in text.splitlines()
                     if not l.startswith(("#", "lang:")))
