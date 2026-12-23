"""English pronunciation helpers shared by check_words_en.py and the archive's check_guide.py (CMUdict = the `pronouncing`
package). HAND holds readings of words CMUdict lacks, each written by us and to be confirmed by ear."""
import re
import pronouncing
from scripts.music_symbolic.stress import EN_LEXICON, arpabet_stress

HAND = {"clickers": "K L IH1 K ER0 Z",      # click + -ers as in stickers S T IH1 K ER0 Z
        "remotes": "R IH0 M OW1 T S",       # remote R IH0 M OW1 T is in CMUdict, the plural is not
        "'em": "AH0 M"}                     # clipped them; CMUdict has only the letter name M: "em" EH1 M
# Words with two pronunciations: the one this song means. Checked, and sent to the singer (the archive's build_en.py).
INTENDED = {"close": "K L OW1 S",           # "come in close", not "to close" (Z)
            "a": "AH0"}                     # the engine takes the lyric "a" for its phoneme en/a (open [a]), not the article
VOW = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
ONSETS = {tuple(x.split()) for x in ("P L|P R|P Y|B L|B R|B Y|T R|T W|D R|D W|K L|K R|K W|K Y|G L|G R|F L|F R|F Y|TH R|SH R|"
          "S P|S T|S K|S M|S N|S L|S W|M Y|V Y|HH Y|S P L|S P R|S T R|S K R|S K W").split("|")}
plain = lambda p: re.sub(r"\d", "", p).split()


def readings(word):
    """(source, [ARPAbet, ...]) of a word."""
    if word in HAND: return "by hand", [HAND[word]]
    if word in INTENDED: return "chosen", [INTENDED[word]]
    if word in EN_LEXICON: return "lexicon", [EN_LEXICON[word]]
    c = pronouncing.phones_for_word(word)
    return ("CMUdict", c) if c else ("none", [])


def fits(arpa, n, stress):
    """The reading has the sung syllable count, and its primary stress is on the marked syllable."""
    s = arpabet_stress(arpa)
    return len(s) == n and (n == 1 or stress is None or s[stress] == 1)


def syllabify(arpa):
    """Phonemes per syllable, consonants between vowels split by the longest legal English onset."""
    p = plain(arpa); v = [i for i, x in enumerate(p) if x in VOW]; cut = [0]
    for a, b in zip(v, v[1:]):
        cut.append(next(k for k in range(a + 1, b + 1) if k == b or (b - k == 1 and p[k] != "NG") or tuple(p[k:b]) in ONSETS))
    return [p[a:b] for a, b in zip(cut, cut[1:] + [len(p)])]


def cluster(phones):
    """Longest run of consonants inside one syllable. The glide Y is not counted (museum M Y UW): Russian writes it in the vowel."""
    best = run = 0
    for x in phones:
        run = 0 if x in VOW else run + (x != "Y"); best = max(best, run)
    return best
