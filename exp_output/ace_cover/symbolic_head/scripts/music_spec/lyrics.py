"""Stress-marked lyric files for the song-spec scorer.

Format (one file per song and language, see data/song_spec/lyrics/):
    # comment
    lang: ru
    [verse]
    В т+ём-ных з+а-лах ...
    [chorus]
    ...

'-' splits syllables inside a word; '+' goes right before the stressed vowel. A monosyllable
without '+' is a function word (unstressed). Punctuation and quotes are ignored.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

RU_VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
PUNCT = re.compile(r"[^\w+\-']", re.UNICODE)


def norm(text: str) -> str:
    """Comparison form of a syllable or word: lowercase, no stress marks, hyphens or punctuation."""
    text = unicodedata.normalize("NFC", text).lower().replace("+", "").replace("-", "")
    return re.sub(r"[^\w']", "", text).replace("'", "")


@dataclass
class Syllable:
    text: str            # display text, without marks
    word: int            # global word index
    stressed: bool       # carries lexical stress (content monosyllables count as stressed)
    poly: bool           # belongs to a polysyllabic word
    line: int            # global line index
    line_end: bool = False


@dataclass
class Lyrics:
    lang: str
    lines: list[list[str]] = field(default_factory=list)       # words with marks, per line
    sections: list[tuple[str, int]] = field(default_factory=list)  # (name, first line index)
    syllables: list[Syllable] = field(default_factory=list)

    def line_syllables(self, line: int) -> list[Syllable]:
        return [s for s in self.syllables if s.line == line]

    def section_of_line(self, line: int) -> str:
        name = ""
        for sec, first in self.sections:
            if first <= line:
                name = sec
        return name


def parse_lyrics(text: str) -> Lyrics:
    lang = ""
    lyr = Lyrics(lang="")
    section = "verse"
    word_i = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("lang:"):
            lang = line.split(":", 1)[1].strip()
            continue
        m = re.fullmatch(r"\[(\w+)\]", line)
        if m:
            section = m.group(1)
            lyr.sections.append((section, len(lyr.lines)))
            continue
        words = [w for w in (PUNCT.sub("", w) for w in line.split()) if w.strip("-'")]
        if lang == "ru":  # vowel-less prepositions (в, к, с) are proclitics of the next word
            merged: list[str] = []
            carry = ""
            for w in words:
                if not any(ch in RU_VOWELS for ch in w):
                    carry += w
                    continue
                merged.append(carry + w)
                carry = ""
            if carry:
                merged.append(carry)
            words = merged
        if not words:  # punctuation-only line: nothing to sing
            continue
        if not lyr.sections:
            lyr.sections.append((section, 0))
        li = len(lyr.lines)
        lyr.lines.append(words)
        for w in words:
            parts = [p for p in w.split("-") if p]
            poly = len(parts) > 1
            for p in parts:
                lyr.syllables.append(Syllable(norm(p), word_i, "+" in p, poly, li))
            word_i += 1
        lyr.syllables[-1].line_end = True
    lyr.lang = lang
    if lang not in ("ru", "en"):
        raise ValueError(f"lyrics need 'lang: ru|en', got {lang!r}")
    return lyr


def load_lyrics(path: str | Path) -> Lyrics:
    return parse_lyrics(Path(path).read_text(encoding="utf-8"))


def dictionary_problems(lyr: Lyrics) -> list[str]:
    """Check syllable counts per word against a dictionary (RU: vowel count; EN: CMUdict when installed)."""
    problems = []
    words: dict[int, list[Syllable]] = {}
    for s in lyr.syllables:
        words.setdefault(s.word, []).append(s)
    try:
        import pronouncing  # optional, EN only
    except ImportError:
        pronouncing = None
    for sylls in words.values():
        word = "".join(s.text for s in sylls)
        n = len(sylls)
        if sum(s.stressed for s in sylls) > 1:
            problems.append(f"{word}: more than one stress mark")
        if n > 1 and not any(s.stressed for s in sylls):
            problems.append(f"{word}: polysyllable without stress mark")
        if lyr.lang == "ru":
            vowels = sum(ch in RU_VOWELS for ch in word)
            if vowels != n:
                problems.append(f"{word}: {n} syllables but {vowels} vowels")
            if "ё" in word and not any(s.stressed and "ё" in s.text for s in sylls):
                problems.append(f"{word}: ё must carry the stress")
        elif pronouncing is not None:
            phones = pronouncing.phones_for_word(word)
            if phones:
                counts = {pronouncing.syllable_count(p) for p in phones}
                if n not in counts:
                    problems.append(f"{word}: {n} syllables, CMUdict says {sorted(counts)}")
                if n > 1:
                    marked = next(i for i, s in enumerate(sylls) if s.stressed) if any(s.stressed for s in sylls) else -1
                    ok = any(len(st) == n and st[marked] == "1" for st in pronouncing.stresses_for_word(word) if marked >= 0)
                    if not ok:
                        problems.append(f"{word}: stress mark on syllable {marked + 1} disagrees with CMUdict")
    return problems
