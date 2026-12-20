"""Diction metrics for sung lines: CER/WER plus consonant scores.

RU voiced-consonant score: every б в г д ж з (and their soft forms) that Russian pronounces voiced in the
reference (not word-final, not before a voiceless obstruent; vowel-less prepositions join the next word) is
aligned to the hypothesis by a character-level Levenshtein alignment and counted as
  voiced   - the hypothesis has a voiced obstruent there (б в г д ж з),
  devoiced - it has the voiceless partner (п ф к т ш с, or щ/ч/ц/х counted as voiceless),
  other    - anything else or deleted.
EN consonant score (CMUdict via `pronouncing`): reference and hypothesis words -> phonemes, aligned; for the
reference's voiced obstruents (B D G V DH Z ZH JH), word-final consonants and plosives (P B T D K G) the share
reproduced exactly.
"""
from __future__ import annotations

import re
import unicodedata

VOICED = set("бвгджз")
VOICELESS_PAIR = {"б": "п", "в": "ф", "г": "к", "д": "т", "ж": "ш", "з": "с"}
VOICELESS = set("пфктшсщчцх")
RU_VOWELS = set("аеёиоуыэюя")
SONORANTS = set("лмнрй")


def normalise(text: str) -> list[str]:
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


def align(a, b) -> list[tuple[int | None, int | None]]:
    """Levenshtein alignment pairs (i in a or None, j in b or None)."""
    n, m = len(a), len(b)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    out, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            out.append((i - 1, None)); i -= 1
        else:
            out.append((None, j - 1)); j -= 1
    return out[::-1]


def wer(ref, hyp) -> float:
    return edit_distance(ref, hyp) / max(len(ref), 1)


def cer(ref, hyp) -> float:
    r, h = " ".join(ref), " ".join(hyp)
    return edit_distance(r, h) / max(len(r), 1)


def ru_voiced_positions(ref_words: list[str]) -> list[int]:
    """Character indices (in ' '.join(ref_words)) of the voiced obstruents pronounced voiced."""
    s = " ".join(ref_words)
    # phonological words: vowel-less words (в, к, с ...) cling to the next word
    out = []
    for i, ch in enumerate(s):
        if ch not in VOICED:
            continue
        k = i + 1
        while k < len(s) and s[k] in "ьъ":
            k += 1
        # skip a space after a vowel-less word
        word_start = s.rfind(" ", 0, i) + 1
        word_end = s.find(" ", i)
        word_end = len(s) if word_end < 0 else word_end
        word = s[word_start:word_end]
        if k < len(s) and s[k] == " " and not any(c in RU_VOWELS for c in word):
            k += 1
        if k >= len(s) or s[k] == " ":
            continue                      # word-final: devoiced in Russian
        nxt = s[k]
        if nxt in RU_VOWELS or nxt in SONORANTS or nxt == "в" or nxt in VOICED:
            out.append(i)
    return out


def ru_voiced_score(ref_words: list[str], hyp_words: list[str]) -> dict:
    r, h = " ".join(ref_words), " ".join(hyp_words)
    pos = ru_voiced_positions(ref_words)
    amap = {i: j for i, j in align(r, h) if i is not None}
    c = {"voiced": 0, "devoiced": 0, "other": 0, "n": len(pos)}
    for i in pos:
        j = amap.get(i)
        hc = h[j] if j is not None else None
        if hc in VOICED:
            c["voiced"] += 1
        elif hc is not None and (hc == VOICELESS_PAIR[r[i]] or hc in VOICELESS):
            c["devoiced"] += 1
        else:
            c["other"] += 1
    return c


EN_VOICED_OBS = {"B", "D", "G", "V", "DH", "Z", "ZH", "JH"}
EN_PLOSIVES = {"P", "B", "T", "D", "K", "G"}
EN_VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}


def en_phones(words: list[str]) -> list[tuple[str, bool]]:
    """(phone, word_final_consonant) for each phone; unknown words are skipped (marked by '?')."""
    import pronouncing
    out = []
    for w in words:
        ph = pronouncing.phones_for_word(w)
        if not ph:
            out.append(("?", False))
            continue
        ps = [re.sub(r"\d", "", p) for p in ph[0].split()]
        last_c = max((k for k, p in enumerate(ps) if p not in EN_VOWELS), default=-1)
        final = last_c == len(ps) - 1
        for k, p in enumerate(ps):
            out.append((p, final and k == last_c))
    return out


def en_consonant_score(ref_words: list[str], hyp_words: list[str]) -> dict:
    r = en_phones(ref_words)
    h = en_phones(hyp_words)
    amap = {i: j for i, j in align([p for p, _ in r], [p for p, _ in h]) if i is not None}
    c = {k: [0, 0] for k in ("voiced_obs", "final_cons", "plosive", "vowel")}
    for i, (p, fin) in enumerate(r):
        if p == "?":
            continue
        j = amap.get(i)
        ok = j is not None and h[j][0] == p
        cats = []
        if p in EN_VOICED_OBS:
            cats.append("voiced_obs")
        if fin:
            cats.append("final_cons")
        if p in EN_PLOSIVES:
            cats.append("plosive")
        if p in EN_VOWELS:
            cats.append("vowel")
        for k in cats:
            c[k][0] += ok
            c[k][1] += 1
    return c


def score_line(lang: str, ref: str, hyp: str) -> dict:
    rw, hw = normalise(ref), normalise(hyp)
    row = {"ref": " ".join(rw), "hyp": " ".join(hw), "wer": round(wer(rw, hw), 3), "cer": round(cer(rw, hw), 3),
           "chars": len(" ".join(rw)), "char_errors": edit_distance(" ".join(rw), " ".join(hw)),
           "words": len(rw), "word_errors": edit_distance(rw, hw)}
    if lang == "ru":
        row["voiced"] = ru_voiced_score(rw, hw)
    else:
        row["cons"] = en_consonant_score(rw, hw)
    return row


def summarise(lang: str, rows: list[dict]) -> dict:
    """Pooled (micro) CER/WER over lines and the consonant scores. A line's character errors are capped at its
    length (CER <= 1), so one ASR repetition loop cannot dominate a song."""
    s = {"cer": round(sum(min(r["char_errors"], r["chars"]) for r in rows) / max(1, sum(r["chars"] for r in rows)), 3),
         "wer": round(sum(r["word_errors"] for r in rows) / max(1, sum(r["words"] for r in rows)), 3),
         "lines": len(rows)}
    if lang == "ru":
        n = sum(r["voiced"]["n"] for r in rows)
        s["voiced_rate"] = round(sum(r["voiced"]["voiced"] for r in rows) / max(1, n), 3)
        s["devoiced_rate"] = round(sum(r["voiced"]["devoiced"] for r in rows) / max(1, n), 3)
        s["voiced_n"] = n
    else:
        for k in ("voiced_obs", "final_cons", "plosive", "vowel"):
            a = sum(r["cons"][k][0] for r in rows)
            b = sum(r["cons"][k][1] for r in rows)
            s[k] = round(a / max(1, b), 3)
            s[k + "_n"] = b
    return s


if __name__ == "__main__":
    ref = "даша за роялем ноктюрн шопена звучит"
    print(ru_voiced_positions(normalise(ref)), [ " ".join(normalise(ref))[i] for i in ru_voiced_positions(normalise(ref))])
    print(score_line("ru", ref, "та ша сара я линдак чен ша пена случит"))
    print(ru_voiced_positions(normalise("в темных залах")), ru_voiced_positions(normalise("в новый год")))


def locate(ref: str, hyp: str) -> tuple[int, int, int]:
    """Semi-global alignment: the substring hyp[a:b] closest to ref (free start/end in hyp). Returns (dist, a, b)."""
    n, m = len(ref), len(hyp)
    prev = [0] * (m + 1)                  # free start: row 0 is all zeros
    start = list(range(m + 1))
    for i in range(1, n + 1):
        cur, cst = [i] + [0] * m, [0] + [0] * m
        for j in range(1, m + 1):
            best, s = prev[j - 1] + (ref[i - 1] != hyp[j - 1]), start[j - 1]
            if prev[j] + 1 < best:
                best, s = prev[j] + 1, start[j]
            if cur[j - 1] + 1 < best:
                best, s = cur[j - 1] + 1, cst[j - 1]
            cur[j], cst[j] = best, s
        cst[0] = 0
        prev, start = cur, cst
    b = min(range(m + 1), key=lambda j: prev[j])
    return prev[b], start[b], b


def score_lines_in_text(lang: str, ref_lines: list[str], hyp_text: str) -> list[dict]:
    """Each reference line scored against its best-matching stretch of a whole-file transcript (for renders
    without line times, e.g. ACE songs that repeat sections)."""
    h = " ".join(normalise(hyp_text))
    rows = []
    for li, r in enumerate(ref_lines):
        rr = " ".join(normalise(r))
        _, a, b = locate(rr, h)
        row = score_line(lang, rr, h[a:b])
        row["line"] = li
        rows.append(row)
    return rows
