"""Gate, score and select song-spec drafts. Design: docs/research/2026-12-20-song-spec-scorer-design.md

Usage:
    python -m scripts.music_spec.score_spec DRAFT.abc [DRAFT.abc ...] [--out results.json]
Each DRAFT.abc needs DRAFT.lyrics.json next to it (see spec.py).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

from . import abc_native
from .harmony import blue_pcs, name_pc, note_role, outer_voice_motion
from .lyrics import dictionary_problems, norm
from .spec import Spec, key_problems, load_draft, meter_problems, syllable_tokens, timing_problems
from .meter import named_pattern_notes, offbeat_held
from .styles import COMMON_PRACTICE, chord_quality, get_style

VOICE_RANGE = (57, 81)          # A3–A5, female lyric voice
MIN_SYLLABLE_S = COMMON_PRACTICE.min_syllable_s  # the common-practice floor; G5 reads the spec's style
MAX_LEAP = 12
MAX_BREATHLESS_S = 10.0
IN_KEY_MIN = 0.80
GROUPS = ("text", "melody", "rhythm", "harmony")
HELD_OUT = ("key_drift", "outer_parallels", "sixteenth_density", "hypermeter_fit")   # reported, never in a mean
#                                                                                       or total
BAND = 0.05


def band(x: float, lo: float, hi: float, falloff: float) -> float:
    if lo <= x <= hi:
        return 1.0
    d = lo - x if x < lo else x - hi
    return max(0.0, 1.0 - d / falloff)


# ---------------------------------------------------------------- gates

def _reading_at(spec: Spec, t: float):
    """The reading of the chord sounding at t (None where no chord sounds)."""
    c = spec.chord_at(t)
    if c is None:
        return None
    return spec.readings()[next(i for i, x in enumerate(spec.chords) if x is c)]


def in_context(spec: Spec, n) -> bool:
    """G3's test for a sung note (spec *Melody rules and the fair in-key share*): not `outside` against the sounding
    chord's reading, or in the key's collection, or one of the style's blue notes in that key (the blue allowance
    over every chord, as before, where note_role grants `blue` only over T and D readings)."""
    key, st = spec.key_at(n.onset), get_style(spec.style)
    pc = n.pitch % 12
    if pc in key.pcs or pc in blue_pcs(key, st):
        return True
    r = _reading_at(spec, n.onset)
    return r is not None and note_role(n.pitch, r, key, st) != "outside"


def gates(spec: Spec) -> dict[str, str | None]:
    """Each gate maps to None (pass) or a failure reason."""
    g: dict[str, str | None] = {}
    notes = spec.notes
    if not notes:
        return {"G0_parse": "no vocal notes"}
    # sidecar vs ABC: keys and where a key may change (spec *Keys per section*), beat groupings (*Draft format*)
    g["G0_parse"] = "; ".join(x for x in (key_problems(spec), meter_problems(spec), timing_problems(spec)) if x) \
        or None

    # G1 lyric coverage
    lyr = spec.lyrics
    if lyr is None:
        g["G1_lyrics"] = "no lyric sidecar"
    elif any(not n.token for n in notes):
        g["G1_lyrics"] = "sidecar token count does not match the vocal notes"
    elif notes[0].token == "_":
        g["G1_lyrics"] = "first note is a melisma continuation"
    else:
        # Design: syllables joined per word must equal the lyric word, and each word must keep its
        # syllable count. Where a syllable boundary falls inside a word (сер-дце / серд-це) is free.
        sung = [s for s, _, _ in syllable_tokens(spec)]
        want = [s.text for s in lyr.syllables]
        words_want: list[list[int]] = []
        for i, syl in enumerate(lyr.syllables):
            if not words_want or lyr.syllables[words_want[-1][0]].word != syl.word:
                words_want.append([])
            words_want[-1].append(i)
        bad = None
        if len(sung) != len(want):
            bad = f"{len(sung)} syllables sung, {len(want)} in the lyrics"
        else:
            for idx in words_want:
                a = "".join(sung[i] for i in idx)
                b = "".join(want[i] for i in idx)
                if a != b:
                    bad = f"word #{lyr.syllables[idx[0]].word}: sung '{'-'.join(sung[i] for i in idx)}' vs lyrics '{b}'"
                    break
        if not bad:  # each syllable must sit on its own lyric line (line breaks drive several scores)
            for i, (_, first, _) in enumerate(syllable_tokens(spec)):
                if first.line != lyr.syllables[i].line:
                    bad = f"syllable #{i} '{want[i]}' sung on line {first.line}, lyric line {lyr.syllables[i].line}"
                    break
        if not bad:  # the lyric file itself must agree with the dictionaries (and mark every stress)
            probs = dictionary_problems(lyr)
            if probs:
                bad = f"lyric file disagrees with the dictionary: {probs[:3]}"
        if bad:
            g["G1_lyrics"] = bad
        else:
            lines_tok = sorted({n.line for n in notes})
            g["G1_lyrics"] = None if len(lines_tok) == len(lyr.lines) else "line count differs from the lyrics"

    # G2 range. Revised 2026-12-20 after the first YuE2 results: register is a free spec parameter
    # (voice.transposition), so the melody must fit the voice range after ONE global transposition,
    # as the YuE2 report's companion metrics allow (D.1). The needed shift is reported by score().
    lo, hi = min(n.pitch for n in notes), max(n.pitch for n in notes)
    g["G2_range"] = (None if hi - lo <= VOICE_RANGE[1] - VOICE_RANGE[0]
                     else f"span {lo}-{hi} ({hi - lo} st) wider than the voice range {VOICE_RANGE}")

    # G3 key
    total = sum(n.dur for n in notes)
    inkey = sum(n.dur for n in notes if in_context(spec, n)) / total
    g["G3_key"] = None if inkey >= IN_KEY_MIN else f"only {inkey:.0%} of vocal duration in {spec.key}"

    # G4 chords on every sung bar
    missing = [i for i, (s, l, _) in enumerate(spec.bars)
               if any(s <= n.onset < s + l and spec.chord_at(n.onset) is None for n in notes)]
    g["G4_chords"] = None if not missing else f"bars without an active chord: {[m + 1 for m in missing][:8]}"

    # G5 singability
    problems = []
    floor = get_style(spec.style).min_syllable_s
    if lyr is not None and g["G1_lyrics"] is None:
        for text, first, run in syllable_tokens(spec):
            if spec.seconds(sum(n.dur for n in run)) < floor:
                problems.append(f"syllable '{text}' at q{first.onset:g} shorter than {floor}s")
    for a, b in zip(notes, notes[1:]):
        breath = b.onset - (a.onset + a.dur) >= 0.25
        if abs(b.pitch - a.pitch) > MAX_LEAP and (a.line == b.line or not breath):
            problems.append(f"leap {b.pitch - a.pitch} at q{b.onset:g}")
    start = notes[0].onset
    for a, b in zip(notes, notes[1:]):
        gap = b.onset - (a.onset + a.dur)
        if gap >= 0.25 or (a.line != b.line and a.line >= 0):
            start = b.onset
        elif spec.seconds(b.onset + b.dur - start) > MAX_BREATHLESS_S:
            problems.append(f"no breath for >{MAX_BREATHLESS_S}s before q{b.onset:g}")
            start = b.onset
    for n in notes:
        if spec.seconds(n.dur) > MAX_BREATHLESS_S:
            problems.append(f"single note of {spec.seconds(n.dur):.1f}s at q{n.onset:g}")
    g["G5_singable"] = "; ".join(problems[:4]) + (f" (+{len(problems) - 4} more)" if len(problems) > 4 else "") if problems else None

    # G6 the song's push cap, only for a style with pushes (common practice keeps its five gates): the same share
    # validate_rhythm enforces on staged drafts, so a hand-made or YuE draft cannot buy stress fit with pushes
    st = get_style(spec.style)
    if st.syncopation.push_offsets:
        n_stressed = sum(s.stressed for s in lyr.syllables) if lyr is not None and g["G1_lyrics"] is None else 0
        n_pushed = len(spec.felt_onsets())
        g["G6_pushes"] = (f"{n_pushed} of {n_stressed} stressed syllables pushed ({100 * n_pushed / n_stressed:.0f} %); "
                          f"the {st.name} style allows at most {100 * st.syncopation.max_push_share:.0f} %"
                          if n_stressed and n_pushed / n_stressed > st.syncopation.max_push_share + 1e-9 else None)
    return g


# ---------------------------------------------------------------- scores

def _words(spec: Spec):
    """Per word: list of (syllable, first note, run) with the lyric Syllable record."""
    toks = syllable_tokens(spec)
    out: dict[int, list] = {}
    for (text, first, run), syl in zip(toks, spec.lyrics.syllables):
        out.setdefault(syl.word, []).append((syl, first, run))
    return list(out.values())


def text_scores(spec: Spec) -> dict[str, float]:
    words = _words(spec)
    felt = spec.felt_onsets()  # pushed stressed syllables are weighed where they are felt (meter.felt)

    def fw(f):
        return spec.metric_weight(felt.get(id(f), f.onset))
    fit, n = 0.0, 0
    for w in words:
        if len(w) < 2:
            continue
        n += 1
        key = [(fw(f), sum(x.dur for x in run)) for _, f, run in w]
        si = next((i for i, (syl, _, _) in enumerate(w) if syl.stressed), None)
        if si is None:  # unmarked word; G1 already fails such a lyric file
            continue
        others = [k for i, k in enumerate(key) if i != si]
        if all(key[si] > o for o in others):
            fit += 1
        elif all(key[si] >= o for o in others):
            fit += 0.5
    stress_fit = fit / n if n else 1.0

    down, bad = 0, 0
    for w in words:
        for syl, f, _ in w:
            if fw(f) == 1.0:
                down += 1
                bad += syl.poly and not syl.stressed
    downbeat = 1 - bad / down if down else 1.0

    ends, good = 0, 0
    notes = spec.notes
    for i, nt in enumerate(notes):
        if nt.line >= 0 and (i + 1 == len(notes) or notes[i + 1].line != nt.line):
            ends += 1
            beat = spec.beat_at(nt.onset)
            gap = (notes[i + 1].onset - nt.onset - nt.dur) if i + 1 < len(notes) else 1.0
            good += gap >= 0.25 or nt.dur >= beat - 1e-6
    return {"stress_fit": stress_fit, "downbeat_function": downbeat, "line_ends": good / ends if ends else 0.0}


def _contour(ph):
    return [(b.pitch > a.pitch) - (b.pitch < a.pitch) for a, b in zip(ph, ph[1:])]


def edit_sim(a, b) -> float:
    """1 - normalised edit distance (YuE2 report, eq. 18)."""
    if not a and not b:
        return 1.0
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return 1 - prev[-1] / max(len(a), len(b))


def parallel_lines(spec: Spec) -> set[frozenset]:
    """Line pairs whose lyrics invite the same melody: syllable counts within one, stress patterns agreeing on
    at least 75 % of positions (ROC's structure rule, Pattison's parallel lines; same rule as staged.similar_lines).
    Repeating the melody on such lines is song form, not a lack of ideas, so it is not penalised."""
    if spec.lyrics is None:
        return set()
    pats = []
    for i in range(len(spec.lyrics.lines)):
        pats.append("".join("/" if x.stressed else "x" for x in spec.lyrics.line_syllables(i)))
    out = set()
    for i, a in enumerate(pats):
        for j in range(i + 1, len(pats)):
            b = pats[j]
            if a and b and abs(len(a) - len(b)) <= 1 and \
                    sum(x == y for x, y in zip(a, b)) / max(len(a), len(b)) >= 0.75:
                out.add(frozenset((i, j)))
    return out


def melody_scores(spec: Spec) -> dict[str, float]:
    phrases = [ph for _, ph in sorted(spec.line_notes().items())] or [spec.notes]
    ivs = [b.pitch - a.pitch for ph in phrases for a, b in zip(ph, ph[1:])]
    conj = sum(abs(i) <= 2 for i in ivs) / len(ivs) if ivs else 0.0
    leaps = [(i, j) for ph in phrases for i, j in zip(
        [b.pitch - a.pitch for a, b in zip(ph, ph[1:])], [b.pitch - a.pitch for a, b in zip(ph[1:], ph[2:])]) if abs(i) > 5]
    recov = sum((i > 0) != (j > 0) and j != 0 for i, j in leaps) / len(leaps) if leaps else 1.0

    parallel = parallel_lines(spec)

    def literal(a, b):
        """A note-for-note repeat the lyrics do not invite (parallel lines may repeat freely)."""
        if frozenset((a[0].line, b[0].line)) in parallel:
            return False
        return [n.pitch for n in a] == [n.pitch for n in b] and [n.dur for n in a] == [n.dur for n in b]

    dev = []
    for i, a in enumerate(phrases):
        best = 0.0
        for j, b in enumerate(phrases):
            if i != j:
                best = max(best, edit_sim(_contour(a), _contour(b)) * (0.0 if literal(a, b) else 1.0))
        dev.append(best)
    repeats = sum(any(literal(a, phrases[j]) for j in range(i)) for i, a in enumerate(phrases))

    recall = 0.5
    if spec.lyrics is not None and phrases and phrases[0][0].line >= 0:
        sec = {ph[0].line: spec.lyrics.section_of_line(ph[0].line) for ph in phrases}
        verse = [ph for ph in phrases if sec[ph[0].line].startswith("verse")]
        chorus = [ph for ph in phrases if sec[ph[0].line].startswith("chorus")]
        if verse and chorus:
            csim = max(edit_sim(_contour(c), _contour(v)) for c in chorus for v in verse)
            lift = (sum(n.pitch for c in chorus for n in c) / sum(len(c) for c in chorus)
                    - sum(n.pitch for v in verse for n in v) / sum(len(v) for v in verse))
            recall = 0.7 * csim + 0.3 * band(lift, 2, 12, 4)
    return {"conjunct": band(conj, 0.55, 0.85, 0.3), "leap_recovery": recov,
            "development": sum(dev) / len(dev) if dev else 0.0,
            "literal_repeat": 1 - repeats / len(phrases), "chorus_recall": recall}


def rhythm_scores(spec: Spec) -> dict[str, float]:
    durs = [round(n.dur, 3) for n in spec.notes]
    c = Counter(durs)
    ent = -sum(v / len(durs) * math.log2(v / len(durs)) for v in c.values())
    phrases = [ph for _, ph in sorted(spec.line_notes().items())] or [spec.notes]
    runs = []
    for ph in phrases:
        best = cur = 1
        for a, b in zip(ph, ph[1:]):
            cur = cur + 1 if abs(a.dur - b.dur) < 1e-6 else 1
            best = max(best, cur)
        runs.append(best / len(ph))
    sr = get_style(spec.style).syncopation
    sync = 0
    felt = spec.felt_onsets()
    named = named_pattern_notes([(n.onset, n.dur) for n in spec.notes],
                                lambda t: (spec.bar_at(t)[0], spec.metre_at(t)), sr.named_patterns)
    for i, n in enumerate(spec.notes):
        if id(n) in felt or i in named:
            continue  # a pushed stressed syllable belongs to the next beat; a named pattern is the style's own
        sync += offbeat_held(n.onset, n.dur, spec.bar_at(n.onset)[0], spec.metre_at(n.onset))
    sync_share = sync / len(spec.notes)
    out = {"duration_entropy": min(1.0, ent / math.log2(6)), "monotony": 1 - sum(runs) / len(runs),
           "syncopation": 0.5 if sync_share == 0 else 0.5 + 0.5 * band(sync_share, *sr.band, 0.2)}
    if sr.sixteenth_density is not None:   # reported (held out) only for a style that names a band
        out["sixteenth_density"] = band(sixteenth_share(spec), *sr.sixteenth_density, 0.2)
    return out


def sixteenth_share(spec: Spec) -> float:
    """The share of notes that start on a sixteenth between eighths (an onset a sixteenth off the eighth grid): how
    much of the line moves at the sixteenth level (sixteenth anticipations, patter)."""
    if not spec.notes:
        return 0.0
    return sum(abs((n.onset * 4) % 2 - 1) < 1e-6 for n in spec.notes) / len(spec.notes)


def harmony_scores(spec: Spec) -> dict[str, float]:
    st = get_style(spec.style)
    readings = spec.readings()
    index = {id(c): i for i, c in enumerate(spec.chords)}

    def fits(pitch: int, c, t: float) -> bool:
        """A chord tone, an extension the style sings as one, or a blue note over a T or D reading (note_role)."""
        return note_role(pitch, readings[index[id(c)]], spec.key_at(t), st) in ("chord_tone", "extension", "blue")
    felt = spec.felt_pitch_onsets()  # a push counts for the pitch only when the note itself reaches the beat
    strong = [n for n in spec.notes if spec.metric_weight(felt.get(id(n), n.onset)) >= 0.5]
    tot = sum(n.dur for n in strong)
    good = 0.0
    for n in strong:  # a held note is judged against each chord it sounds under
        f = felt.get(id(n), n.onset)  # a pushed note belongs to the chord at its felt position until then
        cuts = [n.onset] + [c.time for c in spec.chords if f < c.time < n.onset + n.dur] + [n.onset + n.dur]
        for t0, t1 in zip(cuts, cuts[1:]):
            c = spec.chord_at(max(t0, f))
            good += (t1 - t0) if c and fits(n.pitch, c, max(t0, f)) else 0.0
    fit = good / tot if tot else 0.0

    sung_bars = [b for b in spec.bars if any(b[0] <= n.onset < b[0] + b[1] for n in spec.notes)]
    changes = 0
    prev = None
    for c in spec.chords:
        if prev is not None and c.symbol != prev.symbol and any(b[0] <= c.time < b[0] + b[1] for b in sung_bars):
            changes += 1
        prev = c
    changes += 1  # the first chord of the song counts once, so a one-chord bar scores 1 change per bar
    hr = band(changes / max(1, len(sung_bars)), *st.harmonic_rhythm.band, 1.0)   # the style's band (0.5-2.0 default)

    roots = []
    for c in spec.chords:
        if not roots or roots[-1] != c.bass:
            roots.append(c.bass)
    moves = [(b - a) % 12 for a, b in zip(roots, roots[1:])]
    bass = sum(m in (1, 2, 10, 11, 5, 7) for m in moves) / len(moves) if moves else 0.0

    # cadence at each section end and at the end of the draft, read on harmonic arrival by harmony (Task 8): a
    # tonic arrival of one of the style's closing cadences 0.7, + 0.3 when the approach matches a cadence that
    # arrives on the tonic (PAC, IAC, PC: today's weights credited an approach from V or IV), + 0.5 for a half
    # cadence that is not the song's end. A held tonic and a Picardy third are tonic arrivals.
    ends = []
    bounds = [t for t, _ in spec.sections[1:]] + [spec.bars[-1][0] + spec.bars[-1][1]]
    starts = [0.0] + bounds[:-1]
    line_ends = {id(v[-1]) for v in spec.line_notes().values()}
    progs = spec.progressions()
    closing = [st.cadences[n] for n in sorted(st.closing) if n in st.cadences]
    to_tonic = [c for c in st.cadences.values() if c.arrival.get("degree") == 1]
    half = st.cadences.get("HC")
    for i, end in enumerate(bounds):
        t0 = starts[i]
        own = [n for n in spec.notes if t0 <= n.onset < end]
        # a section counts only if it ends a lyric line (no empty outros, no intro pickups)
        if not own or (spec.lyrics is not None and not any(id(n) in line_ends for n in own)):
            continue
        last = own
        final = spec.chord_at(last[-1].onset + last[-1].dur - 1e-6)
        if final is None:
            ends.append(0.0)
            continue
        j = index[id(final)]
        i0, prog = next((i0, p) for i0, p in reversed(progs) if i0 <= j)
        key = prog.key
        approach, arrival = prog.arrival(j - i0)
        tonic = any(c.arrives(arrival, key) for c in closing)
        dom = half is not None and half.arrives(arrival, key)
        close = tonic and any(c.matches(approach, arrival, key, prog.pre_approach(j - i0)) for c in to_tonic)
        is_last = i == len(bounds) - 1
        ends.append(0.7 * tonic + 0.3 * close + (0.5 * dom if (dom and not is_last) else 0))
    cad = sum(min(1.0, e) for e in ends) / len(ends) if ends else 0.0
    out = {"chord_tone_fit": fit, "harmonic_rhythm": hr, "bass_motion": bass, "cadence": cad,
           "outer_parallels": outer_parallels(spec)}
    if st.form.hypermeter:   # reported (held out) only for a style that names a hypermeter
        out["hypermeter_fit"] = hypermeter_fit(spec, st.form.hypermeter)
    return out


def hypermeter_fit(spec: Spec, group_bars: int) -> float:
    """The share of lyric-line endings whose cadence arrives (harmony's arrival on harmonic change) in the last bar of
    a `group_bars`-bar group, bars counted from the bar of the first chord (composer-fundamentals design,
    *Hypermeter*: a violation in a templated plan, this score elsewhere)."""
    if not spec.chords or not spec.bars:
        return 0.0
    index = {id(c): i for i, c in enumerate(spec.chords)}
    starts = [b[0] for b in spec.bars]
    bar_no = lambda t: max(k for k, s0 in enumerate(starts) if s0 <= t + 1e-9)  # noqa: E731
    first = bar_no(spec.chords[0].time)
    progs = spec.progressions()
    hits = total = 0
    for notes in spec.line_notes().values():
        last = notes[-1]
        final = spec.chord_at(last.onset + last.dur - 1e-6)
        if final is None:
            continue
        j = index[id(final)]
        i0, prog = next((i0, p) for i0, p in reversed(progs) if i0 <= j)
        arrived = spec.chords[i0 + prog.arrival_index(j - i0)]
        total += 1
        hits += (bar_no(arrived.time) - first) % group_bars == group_bars - 1
    return hits / total if total else 0.0


def outer_parallels(spec: Spec) -> float:
    """Parallel fifths and octaves of the melody against the chord bass at chord changes, per chord change
    (reported, held out of the means: spec *Testing*). The melody note is the one sounding at the change."""
    pairs = []
    for c in spec.chords:
        n = next((n for n in spec.notes if n.onset - 1e-9 <= c.time < n.onset + n.dur - 1e-9), None)
        if pairs and pairs[-1][2] == c.symbol:
            continue
        pairs.append((n.pitch if n else None, 48 + c.bass, c.symbol))
    count = changes = 0
    for a, b in zip(pairs, pairs[1:]):
        if a[0] is None or b[0] is None:
            continue
        changes += 1
        count += any(m.kind in ("parallel5", "parallel8") for m in outer_voice_motion([a[0], b[0]], [a[1], b[1]]))
    return count / changes if changes else 0.0


KS_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
KS_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


def ks_key(hist: list[float]) -> tuple[int, bool]:
    def corr(a, b):
        ma, mb = sum(a) / 12, sum(b) / 12
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) or 1.0
        return num / den
    best = max(((corr(hist, [prof[(i - t) % 12] for i in range(12)]), t, m)
                for t in range(12) for m, prof in ((False, KS_MAJOR), (True, KS_MINOR))))
    return best[1], best[2]


def key_weight(tonic, minor, ref_tonic, ref_minor) -> float:
    """MARBLE key-relation weights (YuE2 report, D.1)."""
    if tonic == ref_tonic and minor == ref_minor:
        return 1.0
    if minor == ref_minor and tonic == (ref_tonic + 7) % 12:
        return 0.5
    if minor != ref_minor and tonic == ((ref_tonic + 9) % 12 if not ref_minor else (ref_tonic + 3) % 12):
        return 0.3
    if minor != ref_minor and tonic == ref_tonic:
        return 0.2
    return 0.0


def held_out_scores(spec: Spec) -> dict[str, float]:
    ws = []
    for i in range(0, len(spec.bars), 4):
        s = spec.bars[i][0]
        last = spec.bars[min(i + 3, len(spec.bars) - 1)]
        e = last[0] + last[1]
        hist = [0.0] * 12
        for n in spec.notes:
            if s <= n.onset < e:
                hist[n.pitch % 12] += n.dur
        for c in spec.chords:
            if s <= c.time < e:
                for pc in c.pcs:
                    hist[pc] += 0.5
        if sum(hist) > 0:
            t, m = ks_key(hist)
            ref = spec.key_at(s)
            if ref.mode in ("major", "minor"):
                ws.append(key_weight(t, m, name_pc(ref.tonic), ref.mode == "minor"))
            else:   # a mode: the estimate is right when its diatonic collection is the mode's
                est = {(t + i) % 12 for i in ((0, 2, 3, 5, 7, 8, 10) if m else (0, 2, 4, 5, 7, 9, 11))}
                ws.append(1.0 if est == set(ref.pcs) else key_weight(t, m, name_pc(ref.tonic), ref.is_minor_third))
    return {"key_drift": sum(ws) / len(ws) if ws else 0.0}


def score(spec: Spec) -> dict:
    g = gates(spec)
    out = {"name": spec.name, "key": spec.key, "bpm": spec.bpm, "bars": len(spec.bars),
           "notes": len(spec.notes), "seconds": round(spec.seconds(spec.bars[-1][0] + spec.bars[-1][1]), 1) if spec.bars else 0,
           "gates": g, "pass": all(v is None for v in g.values())}
    if spec.notes:
        lo, hi = min(n.pitch for n in spec.notes), max(n.pitch for n in spec.notes)
        out["range"] = [lo, hi]
        out["transpose_to_range"] = 0 if VOICE_RANGE[0] <= lo and hi <= VOICE_RANGE[1] else (
            min(range(VOICE_RANGE[0] - lo, VOICE_RANGE[1] - hi + 1), key=abs) if hi - lo <= VOICE_RANGE[1] - VOICE_RANGE[0] else None)
    if spec.notes and spec.lyrics is not None and g.get("G1_lyrics") is None:
        groups = {"text": text_scores(spec)}
    else:
        groups = {"text": {"stress_fit": 0.0, "downbeat_function": 0.0, "line_ends": 0.0}}
    if spec.notes:
        groups.update(melody=melody_scores(spec), rhythm=rhythm_scores(spec), harmony=harmony_scores(spec))
        out["held_out"] = held_out_scores(spec)
    out["scores"] = {k: {m: round(v, 4) for m, v in d.items()} for k, d in groups.items()}
    out["means"] = {k: round(sum(v for m, v in d.items() if m not in HELD_OUT) / sum(m not in HELD_OUT for m in d), 4)
                    for k, d in groups.items()}
    return out


def select(results: list[dict]) -> dict:
    """Gates, then non-dominated, then lexicographic bands: text, melody, harmony; best rhythm wins."""
    log = []
    cand = [r for r in results if r["pass"]]
    log.append(f"{len(cand)}/{len(results)} pass the gates")
    if not cand:
        return {"winner": None, "log": log}
    keys = ("text", "melody", "harmony", "rhythm")
    nd = [r for r in cand if not any(all(o["means"][k] >= r["means"][k] for k in keys)
                                     and any(o["means"][k] > r["means"][k] for k in keys) for o in cand if o is not r)]
    log.append(f"{len(nd)} non-dominated: {[r['name'] for r in nd]}")
    for k in ("text", "melody", "harmony"):
        best = max(r["means"][k] for r in nd)
        nd = [r for r in nd if r["means"][k] >= best - BAND]
        log.append(f"within {BAND} of best {k} ({best:.3f}): {[r['name'] for r in nd]}")
    win = max(nd, key=lambda r: r["means"]["rhythm"])
    log.append(f"best rhythm: {win['name']}")
    return {"winner": win["name"], "log": log}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("drafts", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    results = []
    for p in a.drafts:
        try:
            results.append(score(load_draft(p)))
        except abc_native.AbcError as e:
            results.append({"name": Path(p).stem, "gates": {"G0_parse": str(e)}, "pass": False,
                            "means": {k: 0.0 for k in GROUPS}})
        except (ValueError, KeyError, OSError) as e:  # unreadable sidecar or lyric file
            results.append({"name": Path(p).stem, "gates": {"G0_parse": None, "G1_lyrics": f"sidecar: {e!r}"},
                            "pass": False, "means": {k: 0.0 for k in GROUPS}})
    sel = select(results)
    report = {"results": results, "selection": sel}
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    for r in results:
        fails = {k: v for k, v in r["gates"].items() if v}
        print(f"{r['name']:28s} pass={r['pass']!s:5s} " + " ".join(f"{k}={v:.2f}" for k, v in r["means"].items())
              + (f"  FAIL {fails}" if fails else ""))
    print("\n".join(sel["log"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
