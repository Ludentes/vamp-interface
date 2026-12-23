"""Stress-marked lyric files -> ACE-Step 1.5 lyric text.

Input is our lyric-file format (see scripts/music_spec/lyrics.py): '-' splits syllables inside a word, '+' goes right
before the stressed vowel, a monosyllable without '+' is a function word, '#' lines are comments, 'lang:' names the
language, '[section]' lines are tags.

ACE reads lyrics as plain Qwen BPE tokens (token embeddings only, no g2p): every mark below reaches the model as
text, and only what it learned from its training lyrics can make a mark mean anything. Measured on ACE-Step 1.5 turbo
(exp_output/ace_stress/report.md):

  plain    marks removed, ё kept. The baseline.
  acute    U+0301 after the stressed vowel of each polysyllabic word (not on ё, which is always stressed; never on
           monosyllables). Measured for Russian only. Output is NFC: Cyrillic vowels have no precomposed accented
           form, so Russian keeps a separate U+0301 token; Latin vowels compose (é, ó), so English gets ordinary
           accented letters (unmeasured; use plain for English).
  lengthen the stressed vowel doubled (замоок). In text2music it moved the long note onto the stressed syllable more
           often but cost intelligibility; use it only on single problem words (`only=`).

`only` restricts the marking to the given words (compared without marks, lower case, ё folded to е); all other
words are written plain.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from scripts.music_spec.pronounce_ru import respell

ACUTE = "\u0301"
MODES = ("plain", "acute", "lengthen")
VOWELS = set("аеёиоуыэюяaeiouy")
_TOKEN = re.compile(r"^([^\w+]*)([\w+'\-]*[\w+'])([^\w+]*)$", re.UNICODE)


def _key(word: str) -> str:
    w = unicodedata.normalize("NFC", word).lower().replace("+", "").replace("-", "").replace(ACUTE, "")
    return w.replace("ё", "е")


def mark_word(core: str, mode: str = "acute") -> str:
    """One word in lyric-file notation ('за-м+ок') -> ACE text ('замо́к' for acute)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; one of {MODES}")
    core = unicodedata.normalize("NFC", core)
    sylls = core.split("-")
    plain = "".join(s.replace("+", "") for s in sylls)
    if mode == "plain" or "+" not in core or len(sylls) < 2:
        return plain
    if core.count("+") > 1:
        raise ValueError(f"two stress marks in {core!r}")
    i = core.replace("-", "").index("+")          # index of '+' in the word without hyphens
    v = plain[i] if i < len(plain) else ""
    if v.lower() not in VOWELS:
        raise ValueError(f"'+' is not followed by a vowel in {core!r}")
    if mode == "acute":
        if v in "ёЁ":
            return plain
        return unicodedata.normalize("NFC", plain[:i + 1] + ACUTE + plain[i + 1:])
    return plain[:i + 1] + v + plain[i + 1:]          # lengthen


def convert_line(line: str, mode: str = "acute", only: set[str] | None = None) -> str:
    if isinstance(only, str):
        raise TypeError("only= takes a collection of words, not a string")
    keys = {_key(w) for w in only} if only is not None else None
    out = []
    for tok in line.split():
        m = _TOKEN.match(tok)
        if not m or not any(c.lower() in VOWELS for c in m.group(2)):
            t = tok.replace("+", "")
            if any(c.isalpha() for c in t):           # a word the regex missed: still drop syllable hyphens
                t = t.replace("-", "")
            out.append(t)
            continue
        pre, core, post = m.groups()
        use = mode if keys is None or _key(core) in keys else "plain"
        out.append(pre + mark_word(respell(core), use) + post)
    return " ".join(out).replace(" — ", " - ")


def to_ace_lyrics(text: str, mode: str = "acute", only: set[str] | None = None) -> str:
    """Whole lyric file -> ACE lyrics: comments and 'lang:' dropped, a blank line before each [section] tag after the
    first (as exp_output/ace_aas/scripts/run_generation.py:umka_lyrics), every sung line converted."""
    out: list[str] = []
    for raw in text.splitlines():
        l = raw.strip()
        if not l or l.startswith(("#", "lang:")):
            continue
        if l.startswith("["):
            if out:
                out.append("")
            out.append(l)
            continue
        out.append(convert_line(l, mode, only))
    return "\n".join(out)


def load_ace_lyrics(path: str | Path, mode: str = "acute", only: set[str] | None = None) -> str:
    return to_ace_lyrics(Path(path).read_text(encoding="utf-8"), mode, only)
