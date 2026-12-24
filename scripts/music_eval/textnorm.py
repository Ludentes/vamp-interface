"""Text side: lyric parsing, normalisation, edit distance, Whisper hallucination filter.

normalise / edit_distance / hallucination markers are copied from scripts/music_symbolic/qc.py (2026-12-20) so the
harness does not import a module that is being edited by another thread; keep them in step by hand.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path


def normalise(text: str, lang: str = "en") -> list[str]:
    t = unicodedata.normalize("NFC", text).lower().replace("ё", "е")
    t = t.replace("'", "").replace("’", "")
    t = re.sub(r"[^\w\s-]", " ", t).replace("-", " ")
    return t.split()


def edit_distance(a, b) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1]


def cer(ref: list[str], hyp: list[str]) -> float:
    r, h = " ".join(ref), " ".join(hyp)
    return edit_distance(r, h) / max(len(r), 1)


def wer(ref: list[str], hyp: list[str]) -> float:
    return edit_distance(ref, hyp) / max(len(ref), 1)


def marked_lines(path: str | Path) -> list[str]:
    """The sung lines of lyric_lines, with our stress '+' and syllable '-' marks still in place."""
    return [ln for raw in Path(path).read_text(encoding="utf-8").splitlines()
            if (ln := raw.strip()) and not ln.startswith("#") and not ln.lower().startswith("lang:")
            and not re.fullmatch(r"\[[^\]]*\]", ln)]


def lyric_lines(path: str | Path) -> list[str]:
    """Sung lines of a lyric file. Skips blank lines, '#' comments, 'lang:' and [section] tags (also tags with
    text inside, e.g. '[Verse 1 - soft female vocal]'); strips the stress '+' and syllable '-' marks of our own
    lyric format (mu-s+e-um -> museum)."""
    out = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.lower().startswith("lang:") or re.fullmatch(r"\[[^\]]*\]", line):
            continue
        line = line.replace("+", "")
        line = re.sub(r"(?<=\w)-(?=\w)", "", line)   # syllable split inside a word
        out.append(line)
    return out


HALLUCINATION_MARKERS = ("субтитр", "продолжение следует", "dimatorzok", "редактор субтитров", "thanks for watching", "thank you for watching",
                         "subtitles by", "корректор", "amara.org", "игорь негода", "спасибо за просмотр")


def hallucinated(words: list[str], lang: str | None = None, vocab: set[str] | None = None) -> str | None:
    """Subtitle-credit markers, a repetition loop (one word > 40 % of >= 8 words, unless that word is in the
    song's own lyrics: a sung refrain is not a loop, review finding 12), or the wrong script for Russian."""
    text = " ".join(words).lower()
    for m in HALLUCINATION_MARKERS:
        if m in text:
            return f"marker: {m}"
    if len(words) >= 8:
        top = max(words.count(w) for w in set(words))
        top_w = max(set(words), key=words.count)
        if top / len(words) > 0.4 and not (vocab and top_w in vocab):
            return "repetition loop"
    if lang == "ru" and words:
        letters = [c for c in text if c.isalpha()]
        if letters and sum("а" <= c <= "я" for c in letters) / len(letters) < 0.5:
            return "wrong script"
    return None


def word_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if min(len(a), len(b)) <= 2:
        return 0.0
    return 1.0 - edit_distance(a, b) / max(len(a), len(b))


def recall(ref: list[str], hyp: list[str]) -> float:
    """Exact-word multiset recall (the metric of exp_output/music_symbolic/probes/intelligibility_baseline.py)."""
    h: dict[str, int] = {}
    for w in hyp:
        h[w] = h.get(w, 0) + 1
    n = 0
    for w in ref:
        if h.get(w, 0) > 0:
            h[w] -= 1
            n += 1
    return n / max(len(ref), 1)
