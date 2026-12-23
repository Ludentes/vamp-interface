"""Russian words whose spelling misleads a singer: a hard consonant before a written 'е' (флешка is said [флэшка]).

Two readers need telling, and nobody else: the guide singer (phonemes, music_symbolic.stress) and ACE (the lyric text,
music_spec.ace_lyrics). Lyric files, the score, the page and the word scoring keep the normal spelling.
"""
from __future__ import annotations

import re

# stem -> index of the 'е' that follows a hard consonant. Add a word when a listener hears it wrong.
HARD_E = {"флеш": 2}

_PATTERNS = [(re.compile(r"(\+?)".join(re.escape(c) for c in stem), re.IGNORECASE), at) for stem, at in HARD_E.items()]


def has_hard_e(syllable: str) -> bool:
    s = syllable.lower().replace("+", "")
    return any(stem in s for stem in HARD_E)


def respell(text: str) -> str:
    """'фл+еш-ки' -> 'фл+эш-ки': the spelling that is read as the word is said. Stress marks stay in place."""
    def sub(at: int):
        def f(m: re.Match) -> str:
            letters = -1
            out = []
            for ch in m.group(0):
                letters += ch != "+"
                out.append({"е": "э", "Е": "Э"}.get(ch, ch) if ch != "+" and letters == at else ch)
            return "".join(out)
        return f
    for pat, at in _PATTERNS:
        text = pat.sub(sub(at), text)
    return text
