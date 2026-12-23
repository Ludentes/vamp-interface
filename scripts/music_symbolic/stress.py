"""Stage a (part 2): pronunciation overrides, carried to OpenUtau as phonetic hints ("word[ph ph ...]").

Russian: OpenUtau's DIFFS RU phonemizer runs RussianG2p (CMU Sphinx zero_ru phone set), whose stressed vowels are
the doubled/iotated ones (aa ee ii oo uu yy ja je jo ju). We compare the G2P's stressed syllable with the '+' mark
of the lyric file; where they differ we rewrite the vowels (the marked one stressed, the G2P's wrongly stressed one
reduced by standard Moscow reduction) and map the result to CHiAKi's symbols with the voicebank's own replacement
table (dsdict-ru.yaml). Words that already agree are left to the phonemizer.

English: the DiffSinger English phone set has no stress, so stress is carried by the melody; the override fixes
words whose vowel count differs from the number of sung syllables (the phonemizer would put two vowels on one note)
and a small project lexicon for names. Overrides come from CMUdict (the `pronouncing` package) when it has a
variant with the right syllable count and the marked stress.
"""
from __future__ import annotations

import re
from pathlib import Path

from scripts.music_spec.lyrics import RU_VOWELS
from scripts.music_spec.pronounce_ru import has_hard_e

RU_STRESSED = {"aa", "ee", "ii", "oo", "uu", "yy", "ja", "je", "jo", "ju"}
HARD_SIBILANTS = {"sh", "zh", "c"}

# Names and words CMUdict lacks or reads against our intent (ARPAbet, stress digits optional).
EN_LEXICON = {
    "dasha's": "D AA1 SH AH0 Z",     # Даша: stress and vowel of the Russian name (G2P: d ae sh ah z)
    "dasha": "D AA1 SH AH0",
    "chopin": "SH OW1 P AE0 N",
    "umka": "UW1 M K AH0",            # Умка (umka_v2 lyrics): not in CMUdict; Russian /u/, stress on the first
    "umka's": "UW1 M K AH0 Z",
    "a": "AH0",                    # the engine reads the bare lyric "a" as its own phoneme en/a
    "'em": "AH0 M",                # them, said short: no TH
}


def load_replacements(dsdict: Path) -> dict[str, str]:
    """The voicebank's G2P-symbol -> model-symbol table (the `replacements:` block of dsdict-<lang>.yaml)."""
    text = Path(dsdict).read_text(encoding="utf-8")
    block = text.split("\nreplacements:", 1)[1] if "\nreplacements:" in text else ""
    return dict(re.findall(r"-\s*\{from:\s*([^,\s]+),\s*to:\s*([^}\s]+)\}", block))


def load_symbols(dsdict: Path) -> set[str]:
    text = Path(dsdict).read_text(encoding="utf-8")
    return set(re.findall(r"-\s*\{symbol:\s*([^,\s]+),\s*type:", text))


def ru_letters(syllable: str) -> list[str]:
    return [ch for ch in syllable.lower() if ch in RU_VOWELS]


def ru_g2p_stress(raw: list[str], isv: list[bool]) -> list[int]:
    """Syllable indices the G2P stresses (zero_ru: doubled or iotated vowels)."""
    vs = [p for p, v in zip(raw, isv) if v]
    return [k for k, p in enumerate(vs) if p in RU_STRESSED]


def _soft(prev: str) -> bool:
    """zero_ru writes palatalised consonants doubled (pp, tt, ll ...) and uses j/ch/sch as soft too."""
    return prev in ("j", "ch", "sch") or (len(prev) == 2 and prev[0] == prev[1])


def _stressed(letter: str, prev: str) -> str:
    """zero_ru's stressed vowel: iotated forms (ja je jo ju) after a soft consonant or j, as its own dump writes
    (горят ... rr ja, втёмных ... tt jo, спешит ... pp je). The voicebank maps ja/aa, je/ee, jo/oo, ju/uu alike."""
    soft = _soft(prev) or prev == ""
    if letter == "а":
        return "aa"
    if letter == "я":
        return "ja" if soft else "aa"
    if letter == "ё":
        return "jo"
    if letter == "о":
        return "oo"
    if letter == "е":
        return "je" if soft else "ee"
    if letter == "э":
        return "ee"
    if letter == "и":
        return "yy" if prev in HARD_SIBILANTS else "ii"
    if letter == "ы":
        return "yy"
    if letter == "ю":
        return "ju" if soft else "uu"
    return "uu"  # у


def _reduced(letter: str, k: int, stress: int, prev: str) -> str:
    if letter in "ао":
        # first pre-tonic [ʌ] and word-initial (as zero_ru writes оживёт, объект: "a"); elsewhere schwa
        return "a" if k == stress - 1 or prev == "" else "ay"
    if letter in "яеэи":
        return "y" if prev in HARD_SIBILANTS else "i"  # ikanye; after ш ж ц: [ɨ]
    if letter == "ы":
        return "y"
    return "u"  # у ю (ё is always stressed)


def ru_rewrite(raw: list[str], isv: list[bool], syllables: list[str], stress: int) -> list[str] | None:
    """The G2P phonemes with the stress moved to syllable `stress`. None when vowels and syllables disagree."""
    vidx = [i for i, v in enumerate(isv) if v]
    letters = [ru_letters(s) for s in syllables]
    if len(vidx) != len(syllables) or any(len(l) != 1 for l in letters):
        return None
    out = list(raw)
    for k, i in enumerate(vidx):
        prev = raw[i - 1] if i else ""
        if k == stress:
            out[i] = _stressed(letters[k][0], prev)
        elif raw[i] in RU_STRESSED or letters[k][0] in "ао":
            # the G2P's wrongly stressed vowel is reduced; а/о reduction depends on the distance to the stress
            # (first pre-tonic vs elsewhere), so every unstressed а/о of the word is re-derived
            out[i] = _reduced(letters[k][0], k, stress, prev)
    return out


def ru_harden(raw: list[str], isv: list[bool], syllables: list[str]) -> list[str]:
    """The G2P phonemes with a hard consonant where the word is said with one (флешка: ll je -> l ee)."""
    vidx = [i for i, v in enumerate(isv) if v]
    if len(vidx) != len(syllables):
        return raw
    out = list(raw)
    for i, syl in zip(vidx, syllables):
        if has_hard_e(syl) and i and len(raw[i - 1]) == 2 and raw[i - 1][0] == raw[i - 1][1]:
            out[i - 1] = raw[i - 1][0]
            out[i] = {"je": "ee"}.get(raw[i], raw[i])
    return out


def map_symbols(raw: list[str], repl: dict[str, str]) -> list[str]:
    return [repl.get(p, p) for p in raw]


def arpabet_to_symbols(arpa: str, lang: str = "en") -> list[str]:
    return [f"{lang}/" + re.sub(r"\d", "", p).lower() for p in arpa.split()]


def arpabet_stress(arpa: str) -> list[int]:
    return [int(d) for d in re.findall(r"[A-Z]+(\d)", arpa)]


def en_candidate(word: str, n_syll: int, stress: int | None) -> str | None:
    """An ARPAbet pronunciation with n_syll vowels and primary stress on `stress` (lexicon first, then CMUdict)."""
    if word in EN_LEXICON:
        return EN_LEXICON[word]
    import pronouncing
    for ph in pronouncing.phones_for_word(word):
        st = arpabet_stress(ph)
        if len(st) == n_syll and (stress is None or n_syll == 1 or st[stress] == 1):
            return ph
    return None


def plan_overrides(song, g2p: dict, effective: dict[int, list[str]], dsdict: Path) -> dict:
    """Decide the phonetic hint per word.

    g2p: word text -> {"phonemes": [...], "vowels": [...]} (raw base G2P, from the harness --g2p-words).
    effective: word index -> model symbols the phonemizer produced without hints (harness pass 1).
    Returns {"hints": {word_index: "sym sym ..."}, "rows": [...], "changed": n, "checked": n}.
    """
    repl = load_replacements(dsdict)
    symbols = load_symbols(dsdict)
    hints, rows = {}, []
    for w in song.words:
        if not w.notes:
            continue
        n_syll = len(w.syllables)
        eff = effective.get(w.index, [])
        eff_vowels = [p for p in eff if p in symbols and _is_vowel_symbol(p, dsdict)]
        row = {"word": w.marked, "text": w.text, "syllables": n_syll, "mark": w.stress, "effective": " ".join(eff)}
        if song.lang == "ru":
            g = g2p.get(w.text)
            raw, isv = (g["phonemes"], g["vowels"]) if g else ([], [])
            row["g2p"] = " ".join(raw)
            row["g2p_stress"] = ru_g2p_stress(raw, isv)
            row["from_voicebank_dict"] = map_symbols(raw, repl) != eff
            agree = n_syll == 1 or w.stress is None or row["g2p_stress"] == [w.stress]
            if agree and row["from_voicebank_dict"] and g and n_syll > 1 and w.stress is not None:
                # the phonemizer took the word from the voicebank's own word list, so the base G2P's agreement
                # says nothing about what is sung (review finding 5): pin the marked stress with a hint
                agree = False
                row["note"] = "read from the voicebank word list; hint pins the marked stress"
            hard = ru_harden(raw, isv, w.syllables)
            if hard != raw:
                agree = False
                row["note"] = "borrowed word: hard consonant before the written е"
            row["agrees"] = agree
            if not agree:
                new = ru_rewrite(hard, isv, w.syllables, w.stress)
                if new is None:
                    row["problem"] = "vowel count differs from syllable count; left to the phonemizer"
                else:
                    hints[w.index] = " ".join(map_symbols(new, repl))
                    row["override"] = hints[w.index]
        else:
            n_eff_v = len(eff_vowels)
            row["effective_vowels"] = n_eff_v
            need = n_eff_v != n_syll or w.text in EN_LEXICON
            row["agrees"] = not need
            if need:
                cand = en_candidate(w.text, n_syll, w.stress)
                if cand is None:
                    row["problem"] = f"{n_eff_v} vowels for {n_syll} sung syllables and no dictionary variant"
                else:
                    syms = arpabet_to_symbols(cand)
                    missing = [s for s in syms if s not in symbols]
                    if missing:
                        row["problem"] = f"symbols not in the voicebank: {missing}"
                    elif syms == eff:
                        row["agrees"] = True
                        row["note"] = "the phonemizer already reads it as the lexicon does"
                    else:
                        hints[w.index] = " ".join(syms)
                        row["override"] = hints[w.index]
        rows.append(row)
    return {"hints": hints, "rows": rows, "changed": len(hints), "checked": len(rows)}


_VOWEL_CACHE: dict[str, set[str]] = {}


def _is_vowel_symbol(sym: str, dsdict: Path) -> bool:
    key = str(dsdict)
    if key not in _VOWEL_CACHE:
        text = Path(dsdict).read_text(encoding="utf-8")
        _VOWEL_CACHE[key] = set(re.findall(r"-\s*\{symbol:\s*([^,\s]+),\s*type:\s*vowel\}", text))
    return sym in _VOWEL_CACHE[key]


def check_lyric_file(lyrics, g2p: dict) -> list[dict]:
    """Every word of a lyric file against its '+' mark: RU by the G2P's stress, EN by CMUdict's primary stress."""
    from scripts.music_symbolic.score import lyric_words
    out = []
    for w in lyric_words(lyrics):
        n = len(w.syllables)
        row = {"word": w.marked, "syllables": n, "mark": w.stress}
        if lyrics.lang == "ru":
            g = g2p.get(w.text)
            st = ru_g2p_stress(g["phonemes"], g["vowels"]) if g else []
            row["g2p"] = " ".join(g["phonemes"]) if g else None
            row["g2p_stress"] = st
            row["agrees"] = n == 1 or w.stress is None or st == [w.stress]
        else:
            import pronouncing
            phs = pronouncing.phones_for_word(w.text)
            row["cmudict"] = phs[0] if phs else None
            row["in_lexicon"] = w.text in EN_LEXICON
            if n == 1 or w.stress is None:
                row["agrees"] = True
            elif w.text in EN_LEXICON:
                row["agrees"] = arpabet_stress(EN_LEXICON[w.text])[w.stress] == 1
            else:
                row["agrees"] = any(len(arpabet_stress(p)) == n and arpabet_stress(p)[w.stress] == 1 for p in phs) \
                    if phs else None
        out.append(row)
    return out
