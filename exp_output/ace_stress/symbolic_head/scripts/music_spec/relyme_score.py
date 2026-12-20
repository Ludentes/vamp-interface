"""ReLyMe's lyric-melody rules as a second, independent grader for song-spec drafts.

Port of the English objective scorer in Microsoft muzic `relyme/score/` (MIT), commit
2b8739671ba06f819f31f568b8a79da581aaf6f9, paper: Zhang et al., "ReLyMe", ACM MM 2022, arXiv:2207.05688.
Reimplemented, not copied; `file:line` references below point into that commit. Full write-up of the rules,
the port and every deviation: exp_output/song_spec/relyme/report.md.

What ReLyMe scores for English (score_en.py:167-197, weights score_config.py):
    overall   = 0.5 pitch + 0.2 rhythm + 0.3 structure
    pitch     = contour: a sentence ending in '.' must end lower than it began, ',' or '?' higher
    rhythm    = 0.3 sw + 0.7 ps
      sw      = 0.5 aux + 0.5 key: share of syllables NOT breaking "function word (ADP/AUX/CONJ/CCONJ/DET)
                off beats 0 and 2" / "keyword (top-3 frequent noun/adj/propn) off beats 1 and 3"
      ps      = 0.5 mr + 0.5 bp: share of punctuation marks followed by a rest; share of word-internal
                syllables NOT preceded by a gap of half a beat or more (no rest inside a word)
    structure = 0.25 PD + 0.25 DD - 0.5 MD between repeated parts (pitch / duration histogram overlap,
                DTW melody distance)
There is no stress rule in the English scorer; ReLyMe's tone rules are Chinese only.

Our adaptations (each is marked ADAPT in the code):
  * unit: one sung syllable (its first note) instead of one MIDI note; ReLyMe assumes a note per syllable.
  * beat grid: bar-relative beat index from the draft's own bars and meter; strong = beat 0, plus the
    middle beat of an even bar of 4+ beats (4/4: beats 0 and 2, exactly ReLyMe's WEAK_BEAT=[1,3]).
  * sentence marks: ',', '.', '?' as ReLyMe; '!' and '…' count as '.', ';' and ':' as ','. A lyric line
    with no mark at its end gets one from --line-end (default: '.' at a section's end, ',' elsewhere).
  * POS tags: spaCy over the whole lyric, aligned to our words by character offset (ReLyMe zips spaCy tokens
    with words, which slips on contractions and punctuation). Russian uses ru_core_news_sm with the same tag set.
  * structure labels: lyric lines that invite the same melody (score_spec.parallel_lines) share a label;
    ReLyMe reads hand-made labels from a .strct file. No repeated label: structure = None.
Run (needs spaCy models; tests inject a tagger instead):
    uv run --no-project --with spacy --with numpy --with pronouncing \
      --with "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" \
      --with "ru_core_news_sm @ https://github.com/explosion/spacy-models/releases/download/ru_core_news_sm-3.8.0/ru_core_news_sm-3.8.0-py3-none-any.whl" \
      python -m scripts.music_spec.relyme_score data/song_spec/drafts/claude/en_A.abc --out out.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .lyrics import PUNCT, RU_VOWELS, norm
from .spec import REPO, Spec, load_draft, syllable_tokens

TICKS = 480                    # per quarter note (config.py:7)
AUX_POS = ("ADP", "AUX", "CONJ", "CCONJ", "DET")   # word_utils_en.py:10
KEY_POS = ("PROPN", "ADJ", "NOUN")                 # word_utils_en.py:35
KEY_TOPK = 3                                       # word_utils_en.py:11
W_OVERALL = (0.5, 0.2, 0.3)    # pitch, rhythm, structure (score_config.py:3)
W_SW = (0.5, 0.5)              # aux, key (score_config.py:12)
W_PS = (0.5, 0.5)              # missed rests, broken phrases (score_config.py:14)
W_RHYTHM = (0.3, 0.7)          # sw, ps (score_config.py:16)
W_STRUCT = (0.25, 0.25, -0.5)  # PD, DD, MD (score_config.py:19)
BP_GAP = TICKS // 2            # a gap under half a beat inside a word is not a break (score_en.py:116)
MARKS = {".": ".", "!": ".", "…": ".", "?": "?", ",": ",", ";": ",", ":": ","}  # ADAPT: ReLyMe knows , . ?
LINE_END_MODES = ("section", "comma", "period", "none")


# ---------------------------------------------------------------- data

@dataclass
class RNote:
    start: int   # ticks
    end: int
    pitch: int


@dataclass
class RSyl:
    text: str
    word: int
    line: int
    notes: list[RNote]
    in_word: bool          # not the first syllable of its word (word_utils_en.py:68-80)
    strong: bool           # first note inside a strong beat (ReLyMe: floor to the beat)
    stressed: bool = False  # lexical stress from the lyric file; used only by the stress-aware variant
    on_strong: bool = False  # first note exactly on a strong beat; used only by the on-beat variant


@dataclass
class RWord:
    text: str
    line: int
    syls: list[int]
    mark: str = ""         # sentence mark after the word: '', ',', '.', '?'
    pos: str = ""
    aux: bool = False
    keyword: bool = False


@dataclass
class RSong:
    name: str
    lang: str
    words: list[RWord]
    syls: list[RSyl]
    lines: list[str]                       # display text per lyric line
    phrases: list[tuple[int, list[int]]] = field(default_factory=list)  # (structure label, word indices)
    keywords: list[str] = field(default_factory=list)
    tagger: str = ""
    beat_ticks: list[int] = field(default_factory=list)  # beat length (ticks) of each syllable's bar


@dataclass
class Tok:
    idx: int      # character offset in the tagged text
    text: str
    pos: str
    is_stop: bool
    is_punct: bool


Tagger = Callable[[str], list[Tok]]


def spacy_tagger(lang: str) -> Tagger:
    import spacy
    nlp = spacy.load({"en": "en_core_web_sm", "ru": "ru_core_news_sm"}[lang])
    stop = nlp.Defaults.stop_words

    def tag(text: str) -> list[Tok]:
        # word_utils_en.py:37 tests token.text against the stop list and string.punctuation
        return [Tok(t.idx, t.text, t.pos_, t.text in stop, t.is_punct) for t in nlp(text)]
    tag.name = f"spacy:{nlp.meta['name']}-{nlp.meta['version']}"
    return tag


# ---------------------------------------------------------------- lyric text with punctuation

@dataclass
class _W:
    parts: list[str]       # raw word(s) with '+'/'-' marks; >1 when RU proclitics are merged in
    punct: str = ""
    line: int = 0
    line_end: bool = False
    section_end: bool = False


def lyric_words(text: str) -> tuple[str, list[_W]]:
    """Words of a lyric file in the same order as lyrics.parse_lyrics, keeping the punctuation it strips."""
    lang = ""
    rows: list[tuple[str, str]] = []  # ("line", text) or ("section", name)
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("lang:"):
            lang = line.split(":", 1)[1].strip()
            continue
        if re.fullmatch(r"\[(\w+)\]", line):
            rows.append(("section", line))
            continue
        rows.append(("line", line))
    out: list[_W] = []
    li = 0
    for ri, (kind, line) in enumerate(rows):
        if kind != "line":
            continue
        words: list[_W] = []
        for w in line.split():
            core = PUNCT.sub("", w)
            if not core.strip("-'"):
                if words:
                    words[-1].punct += w
                continue
            tail = re.search(r"[^\w+\-']*$", w).group(0)
            words.append(_W([core], tail))
        if lang == "ru":  # mirror parse_lyrics: vowel-less prepositions join the next word
            merged: list[_W] = []
            carry: list[str] = []
            for w in words:
                if not any(ch in RU_VOWELS for ch in w.parts[0]):
                    carry += w.parts
                    continue
                merged.append(_W(carry + w.parts, w.punct))
                carry = []
            if carry:
                merged.append(_W(carry, ""))
            words = merged
        if not words:
            continue
        for w in words:
            w.line = li
        words[-1].line_end = True
        nxt = next((k for k, _ in rows[ri + 1:]), None)
        words[-1].section_end = nxt in (None, "section")
        out.extend(words)
        li += 1
    return lang, out


def sentence_mark(w: _W, line_end: str) -> str:
    marks = [MARKS[c] for c in w.punct if c in MARKS]
    if marks:
        return marks[-1]
    if not w.line_end or line_end == "none":
        return ""
    if line_end == "section":
        return "." if w.section_end else ","
    return "." if line_end == "period" else ","


# ---------------------------------------------------------------- building the song

def _strong(spec: Spec, t: float) -> tuple[bool, bool, int]:
    """ADAPT (config.py:6, SongWrapper.py:79-85): ReLyMe takes (start // quarter) % 4 and calls beats 1 and 3
    weak, i.e. 4/4 counted from tick 0, and a note anywhere inside beat 0 or 2 counts as strong. We count beats
    inside the draft's own bar, in its own meter. -> (inside a strong beat, exactly on it, beat length in ticks)"""
    start, length, meter = spec.bar_at(t)
    beat = spec.beat_length(meter)
    x = (t - start) / beat
    k = math.floor(x + 1e-9)
    nb = round(length / beat)
    strong = k == 0 or (nb % 2 == 0 and nb >= 4 and k == nb // 2)
    return strong, strong and abs(x - k) < 1e-6, round(beat * TICKS)


def _labels(spec: Spec, n_lines: int) -> list[int]:
    """ADAPT: ReLyMe reads one label per sentence from a hand-made .strct file. We give lines that invite the
    same melody (similar syllable count and stress pattern) the same label."""
    from .score_spec import parallel_lines
    parent = list(range(n_lines))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for pair in parallel_lines(spec):
        a, b = sorted(pair)
        parent[find(b)] = find(a)
    return [find(i) for i in range(n_lines)]


def from_spec(spec: Spec, lyrics_text: str, tagger: Tagger | None, line_end: str = "section") -> RSong:
    if spec.lyrics is None or any(not n.token for n in spec.notes):
        raise ValueError("draft has no aligned lyric sidecar")
    lang, raw_words = lyric_words(lyrics_text)
    toks = syllable_tokens(spec)
    lsyl = spec.lyrics.syllables
    if len(toks) != len(lsyl):
        raise ValueError(f"{len(toks)} sung syllables, {len(lsyl)} in the lyrics")
    n_words = (lsyl[-1].word + 1) if lsyl else 0
    if len(raw_words) != n_words:
        raise ValueError(f"punctuation pass found {len(raw_words)} words, lyrics.py found {n_words}")
    words = [RWord(norm("".join(w.parts)), w.line, [], sentence_mark(w, line_end)) for w in raw_words]
    syls: list[RSyl] = []
    beats: list[int] = []
    for i, ((text, first, run), ls) in enumerate(zip(toks, lsyl)):
        notes = [RNote(round(n.onset * TICKS), round((n.onset + n.dur) * TICKS), n.pitch) for n in run]
        strong, exact, bt = _strong(spec, first.onset)
        in_word = bool(syls) and syls[-1].word == ls.word
        syls.append(RSyl(text, ls.word, ls.line, notes, in_word, strong, ls.stressed, exact))
        beats.append(bt)
        words[ls.word].syls.append(i)
    lines = [" ".join("".join(p.replace("+", "").replace("-", "") for p in w.parts)
                      for w in raw_words if w.line == li) for li in range(len(spec.lyrics.lines))]
    song = RSong(spec.name, lang, words, syls, lines, beat_ticks=beats)
    if tagger is not None:
        tag_words(song, raw_words, tagger)
    labels = _labels(spec, len(spec.lyrics.lines))
    song.phrases = [(labels[li], [wi for wi, w in enumerate(words) if w.line == li]) for li in range(len(labels))]
    return song


def tag_words(song: RSong, raw_words: list[_W], tagger: Tagger) -> None:
    """POS per word and ReLyMe's keywords (word_utils_en.py:27-46, 82-131).
    ADAPT: tokens are aligned to words by character offset; a word takes the tag of the first token of its
    head (for a merged Russian proclitic, the content word). Keywords match whole tokens, not substrings."""
    text, spans = "", []
    for w in raw_words:
        for k, p in enumerate(w.parts):
            if text:
                text += " "
            if k == len(w.parts) - 1:
                head = len(text)
            text += p.replace("+", "").replace("-", "").lower()
        spans.append((head, len(text)))
        mark = sentence_mark(w, "none")
        if mark:
            text += mark  # the tagger sees the sentence marks, as in ReLyMe
    toks = tagger(text)
    hot = [t.text for t in toks if not t.is_stop and not t.is_punct and t.pos in KEY_POS]
    song.keywords = [k for k, _ in Counter(hot).most_common(KEY_TOPK)]
    song.tagger = getattr(tagger, "name", "custom")
    for w, (a, b) in zip(song.words, spans):
        mine = [t for t in toks if a <= t.idx < b]
        w.pos = mine[0].pos if mine else ""
        w.aux = w.pos in AUX_POS
        w.keyword = any(t.text in song.keywords for t in mine)


# ---------------------------------------------------------------- rules

def _first(song: RSong, wi: int) -> RNote:
    return song.syls[song.words[wi].syls[0]].notes[0]


def _last(song: RSong, wi: int) -> RNote:
    return song.syls[song.words[wi].syls[-1]].notes[-1]


def n_sents(song: RSong) -> int:
    return max(1, sum(1 for w in song.words if w.mark))  # SongWrapper.py:15, 51-56


def contour(song: RSong) -> tuple[float, list[dict]]:
    """score_en.py:11-48. Faithful quirks kept: the first word is never checked (line 16), and a sentence is
    measured from its first note to its last note only (no peak or shape)."""
    hits, viol = 0, []
    first = song.syls[0].notes[0].pitch
    for i, w in enumerate(song.words):
        if i == 0 or not w.mark:
            continue
        end = _last(song, i).pitch
        ok = (w.mark == "." and end < first) or (w.mark in (",", "?") and end > first)
        hits += ok
        if not ok:
            viol.append({"line": w.line, "word": w.text, "mark": w.mark, "start_pitch": first, "end_pitch": end,
                         "want": "lower" if w.mark == "." else "higher"})
        if i + 1 < len(song.words):
            first = _first(song, i + 1).pitch
    return hits / n_sents(song), viol


def strong_weak(song: RSong, stress_aware: bool = False, on_beat: bool = False
                ) -> tuple[float, float, list[dict], list[dict]]:
    """score_en.py:52-78. ADAPT: per syllable (first note), not per MIDI note. Variants, not part of ReLyMe:
    stress_aware - only the stressed syllable of a keyword must be strong; on_beat - a syllable is strong only
    when it starts exactly on the strong beat (ReLyMe counts the whole beat)."""
    n = len(song.syls)
    aux_v, key_v = [], []
    for s in song.syls:
        w = song.words[s.word]
        strong = s.on_strong if on_beat else s.strong
        if w.aux and strong:
            aux_v.append({"line": s.line, "syllable": s.text, "word": w.text, "pos": w.pos})
        is_key = w.keyword and ((s.stressed or len(w.syls) == 1) if stress_aware else True)
        if is_key and not strong:
            key_v.append({"line": s.line, "syllable": s.text, "word": w.text})
    return 1 - len(aux_v) / n, 1 - len(key_v) / n, aux_v, key_v


def pauses(song: RSong, long_note_counts: bool = False) -> tuple[float, float, list[dict], list[dict]]:
    """score_en.py:81-124. mr: a sentence mark must be followed by a rest (any gap != 0); the song's last word
    is always credited (line 90-92). bp: a syllable inside a word must not follow a gap of half a beat or more.
    long_note_counts is a variant from the paper's text (sect. 3.2.2: a rest OR a long note ends a phrase),
    which the code does not implement; long = at least one beat of the bar."""
    mr, mr_v = 0, []
    for i, w in enumerate(song.words):
        if i + 1 == len(song.words):
            mr += 1
            break
        if not w.mark:
            continue
        last = _last(song, i)
        gap = _first(song, i + 1).start - last.end
        held = long_note_counts and (last.end - last.start) >= song.beat_ticks[w.syls[-1]]
        if gap != 0 or held:
            mr += 1
        else:
            mr_v.append({"line": w.line, "word": w.text, "mark": w.mark})
    inner = [k for k, s in enumerate(song.syls) if s.in_word]
    bp_v = []
    for k in inner:
        gap = song.syls[k].notes[0].start - song.syls[k - 1].notes[-1].end
        if gap >= BP_GAP:
            bp_v.append({"line": song.syls[k].line, "word": song.words[song.syls[k].word].text,
                         "syllable": song.syls[k].text, "gap_beats": gap / TICKS})
    bp = 1 - len(bp_v) / len(inner) if inner else 1.0  # ADAPT: ReLyMe divides by zero here
    return mr / n_sents(song), bp, mr_v, bp_v


# ---- structure: md.py / pd_dd.py / midi_adjust.py

ALIGN = None
VOCAB = [x / 100 for x in range(25, 3325, 25)]  # durations in quarters (md.py:13-17)
VOCAB_SET = set(VOCAB)


def _vocab(dur_ticks: int) -> float:
    """md.py:57-62: floor to sixteenths, at least one sixteenth, out of range -> the longest value."""
    beat = dur_ticks // (TICKS // 4)
    if beat == 0:
        beat = 1
    beat = beat / 4
    return beat if beat in VOCAB_SET else VOCAB[-1]


def melody_tokens(word_notes: list[list[RNote]]) -> list:
    """md.py:56-99: (pitch, dur) pairs, 128 = rest, ALIGN before each word after the first."""
    out: list = []
    last_end = word_notes[0][0].start
    for k, notes in enumerate(word_notes):
        if k:
            out.append(ALIGN)
        for n in notes:
            if n.start != last_end:
                out.append((128, _vocab(n.start - last_end)))
            out.append((n.pitch, _vocab(n.end - n.start)))
            last_end = n.end
    out.append(ALIGN)
    return out


def _overlap(a: list[float], b: list[float]) -> float:
    sa, sb = sum(a) or 1, sum(b) or 1
    return sum(min(x / sa, y / sb) for x, y in zip(a, b))  # pd_dd.py:69-76


def pitch_hist(tokens) -> list[float]:
    cnt = [0.0] * 129
    for t in tokens:
        if t is ALIGN or t[0] == 128:
            continue
        p = t[0]
        if p <= 60:
            p = 60 + p % 12
        elif p >= 84:
            p = 72 + p % 12
        cnt[p] += 1
    return cnt  # pd_dd.py:21-30


def word_durations(tokens) -> list[float]:
    out, cur = [], 0.0
    for t in tokens:
        if t is ALIGN:
            if cur in VOCAB_SET:
                out.append(cur)
            cur = 0.0
        else:
            cur += t[1]
    return out  # pd_dd.py:44-72 (separate, use_word=True)


def dur_hist(durs: list[float]) -> list[float]:
    cnt = [0.0] * len(VOCAB)
    if not durs:
        return cnt
    lo = min(durs)
    for d in durs:
        cnt[min(int(d / lo), len(cnt) - 1)] += 1
    return cnt  # pd_dd.py:32-42


def flat_pitch(tokens) -> list[int]:
    pairs = [t for t in tokens if t is not ALIGN]
    lo = min(d for _, d in pairs)
    flat: list[int] = []
    for p, d in pairs:
        if p == 128:
            if flat:
                flat.extend([flat[-1]] * int(d * 4))
            continue
        if p < 60:
            p = 60 + p % 12
        elif p >= 84:
            p = 72 + p % 12
        flat.extend([p] * int(d * 4))
    freq = int(lo * 4)
    return [flat[i * freq] for i in range(len(flat) // freq)]  # md.py:23-45, 111-118


def dtw_cost(a: list[float], b: list[float]) -> float:
    """Total cost of the standard DTW path, |x - y| per cell (dtw.accelerated_dtw, euclidean, warp=1)."""
    inf = float("inf")
    prev = [0.0] + [inf] * len(b)
    for x in a:
        cur = [inf]
        for j, y in enumerate(b, 1):
            cur.append(abs(x - y) + min(prev[j - 1], prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def melody_distance(ta, tb) -> float:
    a, b = flat_pitch(ta), flat_pitch(tb)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return dtw_cost([x - ma for x in a], [y - mb for y in b]) / len(b)  # md.py:120-126


def split_pairs(labels: list[int]) -> list[tuple[int, int]]:
    """midi_adjust.py:453-491: part 1 runs up to the first repeated label; each part-1 label that occurs in part 2
    is paired with its first occurrence there."""
    seen: list[int] = []
    split = -1
    for i, s in enumerate(labels):
        if s not in seen:
            seen.append(s)
        else:
            split = i
            break
    if split < 0:
        return []
    rest = labels[split:]
    return [(i, len(seen) + rest.index(t)) for i, t in enumerate(seen) if t in rest
            and len(seen) + rest.index(t) < len(labels)]


def structure(song: RSong) -> dict | None:
    pairs = split_pairs([lab for lab, _ in song.phrases])
    if not pairs:
        return None
    a_words, b_words = [], []
    for i, j in pairs:
        a_words += [[n for k in song.words[w].syls for n in song.syls[k].notes] for w in song.phrases[i][1]]
        b_words += [[n for k in song.words[w].syls for n in song.syls[k].notes] for w in song.phrases[j][1]]
    ta, tb = melody_tokens(a_words), melody_tokens(b_words)
    pd = _overlap(pitch_hist(ta), pitch_hist(tb))
    dd = _overlap(dur_hist(word_durations(ta)), dur_hist(word_durations(tb)))
    md = melody_distance(ta, tb)
    return {"pd": pd, "dd": dd, "md": md, "pairs": [[i, j] for i, j in pairs],
            "struct": W_STRUCT[0] * pd + W_STRUCT[1] * dd + W_STRUCT[2] * md}


# ---------------------------------------------------------------- scoring

def score_song(song: RSong) -> dict:
    c, c_v = contour(song)
    aux, key, aux_v, key_v = strong_weak(song)
    mr, bp, mr_v, bp_v = pauses(song)
    sw = W_SW[0] * aux + W_SW[1] * key
    ps = W_PS[0] * mr + W_PS[1] * bp
    rhythm = W_RHYTHM[0] * sw + W_RHYTHM[1] * ps
    st = structure(song)
    pitch_rhythm = W_OVERALL[0] * c + W_OVERALL[1] * rhythm
    out = {
        "name": song.name, "lang": song.lang, "tagger": song.tagger, "keywords": song.keywords,
        "sentences": n_sents(song),
        "scores": {"contour": c, "aux": aux, "key": key, "sw": sw, "mr": mr, "bp": bp, "ps": ps,
                   "rhythm": rhythm, "pd": st and st["pd"], "dd": st and st["dd"], "md": st and st["md"],
                   "structure": st and st["struct"]},
        "structure_pairs": st and st["pairs"],
        "overall": pitch_rhythm + W_OVERALL[2] * st["struct"] if st else None,
        "overall_no_struct": pitch_rhythm / (W_OVERALL[0] + W_OVERALL[1]),
    }
    _, key_s, _, _ = strong_weak(song, stress_aware=True)
    aux_b, key_b, _, _ = strong_weak(song, on_beat=True)
    mr_long, _, _, _ = pauses(song, long_note_counts=True)
    out["variants"] = {"key_stressed_only": key_s, "aux_on_beat": aux_b, "key_on_beat": key_b,
                       "mr_rest_or_long_note": mr_long}
    per_line: dict[int, dict] = {}
    for rule, items in (("contour", c_v), ("aux_on_strong", aux_v), ("key_on_weak", key_v),
                        ("no_rest_at_mark", mr_v), ("rest_in_word", bp_v)):
        for v in items:
            per_line.setdefault(v["line"], {"text": song.lines[v["line"]]}).setdefault(rule, []).append(v)
    out["violations"] = {str(k): per_line[k] for k in sorted(per_line)}
    return out


def score_draft(abc_path: str | Path, tagger_for: Callable[[str], Tagger] | None = None,
                line_end: str = "section") -> dict:
    spec = load_draft(abc_path)
    side = json.loads(Path(abc_path).with_suffix(".lyrics.json").read_text(encoding="utf-8"))
    lp = Path(side["lyrics"])
    text = (lp if lp.is_absolute() else REPO / lp).read_text(encoding="utf-8")
    lang = spec.lyrics.lang if spec.lyrics else ""
    tagger = (tagger_for or spacy_tagger)(lang)
    return score_song(from_spec(spec, text, tagger, line_end))


def _short(v: dict) -> str:
    return v.get("syllable") or v.get("word")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("drafts", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--line-end", choices=LINE_END_MODES, default="section",
                    help="mark for a lyric line that ends without punctuation (default: '.' at a section end)")
    ap.add_argument("--no-lines", action="store_true", help="table only, no per-line violations")
    a = ap.parse_args(argv)
    taggers: dict[str, Tagger] = {}

    def tagger_for(lang):
        if lang not in taggers:
            taggers[lang] = spacy_tagger(lang)
        return taggers[lang]
    results = []
    for p in a.drafts:
        try:
            r = score_draft(p, tagger_for, a.line_end)
        except (ValueError, KeyError, OSError) as e:
            r = {"name": Path(p).stem, "error": repr(e)}
        r["draft"] = str(p)
        results.append(r)
    if a.out:
        Path(a.out).write_text(json.dumps({"line_end": a.line_end, "results": results}, ensure_ascii=False,
                                          indent=1), encoding="utf-8")
    cols = ("contour", "aux", "key", "mr", "bp", "rhythm", "pd", "dd", "md", "structure")
    print(f"{'draft':24s} " + " ".join(f"{c[:6]:>6s}" for c in cols) + "  overall  no_struct")
    for r in results:
        label = "/".join(Path(r["draft"]).parts[-2:])[:24]
        if "error" in r:
            print(f"{label:24s} ERROR {r['error']}")
            continue
        s = r["scores"]
        f = lambda x: "     -" if x is None else f"{x:6.2f}"  # noqa: E731
        print(f"{label:24s} " + " ".join(f(s[c]) for c in cols) + f"  {f(r['overall'])}   {f(r['overall_no_struct'])}")
    if not a.no_lines:
        for r in results:
            if "error" in r or not r["violations"]:
                continue
            print(f"\n{r['draft']}  keywords={r['keywords']}")
            for li, v in r["violations"].items():
                parts = [f"{k}[{', '.join(_short(x) for x in v[k])}]" for k in v if k != "text"]
                print(f"  L{int(li) + 1} {v['text'][:48]:48s} " + " ".join(parts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
