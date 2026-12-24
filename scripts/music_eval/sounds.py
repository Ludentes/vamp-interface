"""Lost words that are only *written* differently: «будит» written «будет» sounds the same.

Both texts become one row of sounds each, are aligned, and a lost word counts as "same sound" when all its sounds are
found in one unbroken piece at its own place. A sound is a set of possibilities, because the recogniser's text has no
stress marks (an unstressed о may be [a]). Russian: rules below; English: the CMU dictionary (package `pronouncing`).
This does not decide what was sung; it lists words for the ear. docs/research/2026-12-24-measure-repair.md"""
from __future__ import annotations

import re
from collections import Counter

from .textnorm import normalise, recall

DEVOICE = dict(zip("бвгджз", "пфктшс"))
VOICE = {v: k for k, v in DEVOICE.items()}
PAIRED_VOICED = set("бгджз")                    # в does not voice its neighbour
VOICELESS = set("пфктшсхцчщ")
HARD_ONLY = set("жшц")
# Ä Ö Ü ä: the vowel after a soft consonant (люк is not лук). е may stand for ё.
STRESSED = {"а": "A", "я": "Ä", "о": "O", "ё": "Ö", "э": "E", "е": "EÖ", "и": "I", "ы": "Y", "у": "U", "ю": "Ü"}
REDUCED = {"а": "a", "о": "a", "я": "i", "э": "iy", "е": "i", "ё": "Ö", "и": "i", "ы": "y", "у": "U", "ю": "Ü"}
ONE_KIND = {"Ä": "A", "Ö": "O", "Ü": "U", "ä": "a"}      # after ж ш ц ч щ there is no soft / hard pair
VOWELS = set(STRESSED)
CLUSTERS = [("стн", "сн"), ("здн", "зн"), ("лнц", "нц"), ("ться", "ца"), ("тся", "ца"), ("сч", "щ"), ("зч", "щ")]


def _hard_end(word: str) -> bool:
    """Does the word end in a hard consonant? Then a following и is said ы: «экран и» = «экраны»."""
    return bool(word) and word[-1] not in VOWELS | set("ьйчщ")


def _ru(word: str, stress: int | None, known: bool, before: str = "") -> list[frozenset]:
    """Sounds of one word after the word `before`. `stress`: index of the stressed vowel letter; known=False: any vowel may be stressed."""
    w = "ш" + word[1:] if word.startswith("что") else word
    for a, b in CLUSTERS:
        at = w.find(a)
        if at >= 0 and (stress is None or stress < at or stress >= at + len(a)):
            stress = stress + len(b) - len(a) if stress is not None and stress > at else stress
            w = w[:at] + b + w[at + len(a):]
    out: list[frozenset] = []
    cons: list[int] = []                         # places in out that hold a plain consonant letter
    for i, c in enumerate(w):
        prev, nxt = w[i - 1] if i else "", w[i + 1] if i + 1 < len(w) else ""
        if c in VOWELS:
            s, r = set(STRESSED[c]), set("ä" if c == "я" and not nxt else REDUCED[c])      # неделя is not недели
            if prev and prev in "жшцчщ":
                s, r = {ONE_KIND.get(x, x) for x in s}, {ONE_KIND.get(x, x) for x in r}
            if prev in HARD_ONLY and prev:
                s, r = {"Y" if x == "I" else x for x in s}, {"y" if x == "i" else x for x in r}
            v = s | r if not known else (s if i == stress else r)
            if c == "и" and not prev and _hard_end(before):
                v = {"Y" if x == "I" else "y" for x in v}
            if c in "яюеё" and (not prev or prev in "ьъ") or c in "яюеёи" and prev and prev in VOWELS:   # музее = музеи
                out.append(frozenset("j"))
            out.append(frozenset(v))
        elif c == "й":
            out.append(frozenset("j"))
        elif c in "ьъ":
            if c == "ь" and nxt not in VOWELS and prev not in HARD_ONLY | set("чщ"):
                out.append(frozenset("'"))
        else:
            cons.append(len(out))
            out.append(frozenset(c))
    voiced_next = None                           # voicing runs backwards through a cluster; a word ends voiceless
    for k in range(len(out) - 1, -1, -1):
        if k not in cons:
            if out[k] != frozenset("'"):
                voiced_next = "free"
            continue
        c = next(iter(out[k]))
        if voiced_next in (None, "no") and c in DEVOICE:
            c = DEVOICE[c]
        elif voiced_next == "yes" and c in VOICE:
            c = VOICE[c]
        out[k] = frozenset(c)
        voiced_next = "yes" if c in PAIRED_VOICED else "no" if c in VOICELESS else "free" if voiced_next != None else None
    return [s for k, s in enumerate(out) if not (k and k in cons and k - 1 in cons and out[k - 1] == s)]


def _en(word: str) -> list[frozenset]:
    import pronouncing
    p = pronouncing.phones_for_word(word)
    if not p:
        return [frozenset(c) for c in word]
    return [frozenset({"AH" if x in ("AH0", "IH0") else re.sub(r"\d", "", x)}) for x in p[0].split()]


def _ref_words(line: str, lang: str, marked: bool = True) -> list[tuple[str, int | None, bool]]:
    """(word, stressed letter, stress known). '+' stands before the stressed vowel, '-' splits syllables. In a marked
    lyric a word with one vowel and no '+' is unstressed; every other word without '+' is unknown."""
    out = []
    for raw in re.sub(r"(?<=\w)-(?=\w|\+)", "", line).split():
        plain = normalise(raw.replace("+", ""), lang)
        if len(plain) != 1:
            out += [(w, None, False) for w in plain]
            continue
        head = raw[: raw.index("+")] if "+" in raw else None
        at = len("".join(normalise(head, lang))) if head is not None else None
        out.append((plain[0], at, at is not None or marked and sum(c in VOWELS for c in plain[0]) < 2))
    return out


def _align(a: list[frozenset], b: list[frozenset]) -> list[int | None]:
    """For every sound of a: the place in b it is matched with, or None."""
    n, m = len(a), len(b)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    D[0] = list(range(m + 1))
    for i in range(1, n + 1):
        ai, up, cur = a[i - 1], D[i - 1], D[i]
        for j in range(1, m + 1):
            cur[j] = min(up[j - 1] + (0 if ai & b[j - 1] else 1), up[j] + 1, cur[j - 1] + 1)
    out: list[int | None] = [None] * n
    i, j = n, m
    while i and j:
        ok = bool(a[i - 1] & b[j - 1])
        if D[i][j] == D[i - 1][j - 1] + (0 if ok else 1):
            out[i - 1] = j - 1 if ok else None
            i, j = i - 1, j - 1
        elif D[i][j] == D[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out


def compare(lines: list[str], heard: list[str], lang: str) -> dict:
    """lines: lyric lines with our marks; heard: the recogniser's normalised words."""
    marked = any("+" in ln for ln in lines)
    ref = [w for ln in lines for w in _ref_words(ln, lang, marked)]
    words = [w for w, *_ in ref]
    left = Counter(words) - Counter(heard)
    lost_n = sum(left.values())
    A, spans = [], []
    for k, (w, at, known) in enumerate(ref):
        s = _ru(w, at, known, words[k - 1] if k else "") if lang == "ru" else _en(w)
        spans.append((len(A), len(A) + len(s)))
        A += s
    B, starts, ends, owner = [], set(), set(), []
    for k, w in enumerate(heard):
        s = _ru(w, None, False, heard[k - 1] if k else "") if lang == "ru" else _en(w)
        starts.add(len(B))
        B += s
        owner += [k] * len(s)
        ends.add(len(B) - 1)
    m = _align(A, B)
    matched = {x for x in m if x is not None}
    pieces: dict[int, list[int]] = {}                 # heard word -> its sounds in B
    for x, k in enumerate(owner):
        pieces.setdefault(k, []).append(x)
    # a heard word that is needed for an exact match is not free to stand for another word
    spare = {w: n - min(n, words.count(w)) for w, n in Counter(heard).items()}
    used: dict[str, set[int]] = {}
    same_at: Counter = Counter()
    for (w, *_), (i0, i1) in zip(ref, spans):
        hit = m[i0:i1]
        if not left.get(w) or not hit or None in hit or hit[-1] - hit[0] != i1 - i0 - 1:
            continue
        before = i0 == 0 and hit[0] == 0 or i0 > 0 and m[i0 - 1] == hit[0] - 1
        after = i1 == len(A) and hit[-1] == len(B) - 1 or i1 < len(A) and m[i1] == hit[-1] + 1
        whole = (before or hit[0] in starts) and (after or hit[-1] in ends)
        if not whole or (i1 - i0 <= 2 and not (before and after)):
            continue
        ks = sorted({owner[x] for x in hit})
        if [heard[k] for k in ks] == [w]:
            continue                                  # the word itself, found: not one of the lost places
        if any(x not in matched for k in ks for x in pieces[k]):
            continue                                  # a piece of another word: тот in метод
        if any(k not in used.get(heard[k], ()) and len(used.get(heard[k], ())) >= spare[heard[k]] for k in ks):
            continue
        for k in ks:
            used.setdefault(heard[k], set()).add(k)
        same_at[w] += 1
    lost, same = [], []
    seen: Counter = Counter()
    for w in words:
        if seen[w] < left.get(w, 0):
            seen[w] += 1
            lost.append(w)
            if seen[w] <= same_at.get(w, 0):
                same.append(w)
    r = recall(words, heard) if words else 0.0
    return {"word_recall_sound": round((len(words) - lost_n + len(same)) / max(len(words), 1), 3) if words else round(r, 3),
            "lost_words": lost, "same_sound_words": same}
