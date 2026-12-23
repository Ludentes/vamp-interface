"""The word rules check_rules.py cannot see in English (its cluster rule reads Cyrillic letters), on the compiled draft:
no consonant cluster in a syllable on an off-beat eighth; every word has a reading with the sung syllables and stress.
Clusters are counted in phonemes, not letters: 'ck', 'sh', 'll' are one sound.
Usage (repo root): .venv-music/bin/python -m exp_output.fundamentals_acceptance.jazz_en.check_words_en DRAFT.abc"""
import sys
from scripts.music_spec.spec import load_draft, syllable_tokens
from scripts.music_symbolic.score import lyric_words
from exp_output.fundamentals_acceptance.jazz_en import english as EN

sp = load_draft(sys.argv[1]); toks = syllable_tokens(sp); bad, note, k, seen = [], [], 0, set()
for w in lyric_words(sp.lyrics):
    n = len(w.syllables); src, rs = EN.readings(w.text); ok = [r for r in rs if EN.fits(r, n, w.stress)]
    if not ok:
        bad.append(f"line {w.line + 1} '{w.text}': no reading with {n} syllables and the marked stress ({src}: {rs or 'word unknown, add it to HAND in english.py'})")
    else:
        syl = EN.syllabify(ok[0])
        for j in range(n):
            t, first, run = toks[k + j]; dur = run[-1].onset + run[-1].dur - first.onset
            if abs(first.onset % 1) > 1e-6 and dur <= .5 + 1e-6 and EN.cluster(syl[j]) > 1:
                bad.append(f"line {w.line + 1} '{t}' ({w.text}, {' '.join(syl[j])}): consonant cluster on an off-beat eighth")
        if src != "CMUdict" and w.text not in seen: note.append(f"'{w.text}' read {src}: {ok[0]}")
    seen.add(w.text); k += n
assert k == len(toks)
print("WORD RULES:", "all pass" if not bad else f"{len(bad)} broken")
for x in bad: print("  -", x)
for x in note: print("  note:", x)
sys.exit(bool(bad))
