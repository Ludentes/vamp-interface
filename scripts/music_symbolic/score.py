"""Stage a: song spec -> song (form, transposition, words, vocal note events).

A `Song` is the draft as it will be rendered:
- transposed into CHiAKi's stable range (rule in `choose_transpose`);
- with a song form: the draft's own intro/outro when it has them, otherwise a 2-bar piano intro (the last two
  bars of the song quoted by the right hand) and a 2-bar outro (IV - I) (rule in `build_song`);
- with words rebuilt from the stress-marked lyric file, and the vocal as note events with OpenUtau lyrics:
  the word on its first note, "+" on its other syllables, "+~" on melisma notes (vowel extension), and an
  optional "AP" breath note before each phrase.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from fractions import Fraction

from scripts.music_spec import abc_native
from scripts.music_spec.harmony import KeySpec, name_pc
from scripts.music_spec.lyrics import RU_VOWELS, norm
from scripts.music_spec.meter import Metre
from scripts.music_spec.spec import Chord, Note, Spec, parse_chord, syllable_tokens

# CHiAKi v1.8.1 readme: "Recommended range: C3-G5 (most stable) ... Above G#5 the pronunciation becomes unclear".
VOCAL_LOW, VOCAL_HIGH = 48, 77  # C3 .. F5: two semitones of margin under the stable top G5
BREATH_MIN_REST_Q = 0.5           # a rest of at least an eighth before a phrase gets a breath
BREATH_MAX_Q = 0.5


def transpose_key(key: KeySpec, semis: int) -> KeySpec:
    """The same mode `semis` semitones away, spelled with the fewest accidentals (harmony.KeySpec.transposed)."""
    return key.transposed(semis)


def _name(pc: int, key: KeySpec) -> str:
    return re.sub(r"-?\d+$", "", key.spell(60 + pc % 12))


def transpose_chord(c: Chord, semis: int, key: KeySpec, dt: float = 0.0) -> Chord:
    """The chord moved by `semis`, its root and bass respelled in `key` (the transposed key), and by `dt` quarters."""
    if semis == 0 and dt == 0.0:
        return c
    m = re.fullmatch(r"([A-G](?:bb|##|b|#)?)(.*?)(?:/([A-G](?:bb|##|b|#)?))?", c.symbol)
    root = _name(name_pc(m.group(1)) + semis, key)
    bass = "/" + _name(name_pc(m.group(3)) + semis, key) if m.group(3) else ""
    return parse_chord(c.time + dt, root + m.group(2) + bass)


# Tessitura (diction study, 2026-12-21): the first finals sat at medians A4-A#4 (the range rule above only fitted the
# outer range); Kirill found the voice too high and hard to understand. The default now aims the median sung
# pitch at TESSITURA_MEDIAN, keeping every note inside [VOCAL_LOW, VOCAL_HIGH]. None = the old smallest-shift rule.
TESSITURA_MEDIAN: int | None = 64   # E4; set from exp_output/music_symbolic/ru_diction/report.md


def choose_transpose(pitches: list[int], low: int = VOCAL_LOW, high: int = VOCAL_HIGH,
                     target_median: int | None = None) -> int:
    """With target_median: the shift that puts the median pitch closest to it (down preferred on a tie) with every
    note in [low, high]. Without: the smallest shift (fewest semitones; down preferred on a tie) that fits; 0 when
    the melody already fits. Raises if no shift fits (range wider than the window)."""
    lo, hi = min(pitches), max(pitches)
    if hi - lo > high - low:
        raise ValueError(f"vocal range {lo}-{hi} is wider than the singer window {low}-{high}")
    fits = [s for s in range(-36, 37) if lo + s >= low and hi + s <= high]
    if not fits:
        raise ValueError("no transposition fits")
    if target_median is not None:
        med = sorted(pitches)[len(pitches) // 2]
        return min(fits, key=lambda s: (abs(med + s - target_median), s))
    return min(fits, key=lambda s: (abs(s), s))


@dataclass
class Word:
    index: int
    text: str                 # display/lyric text: lowercase, stress marks and hyphens removed, apostrophes kept
    marked: str               # as in the lyric file, with '+' and '-'
    syllables: list[str]
    stress: int | None        # index of the '+'-marked syllable, None for an unmarked monosyllable
    line: int
    notes: list[int] = field(default_factory=list)   # indices into Song.vocal (syllable + melisma notes)


@dataclass
class VNote:
    onset: float
    dur: float
    pitch: int
    kind: str                 # word | cont | melisma | breath
    word: int = -1
    line: int = -1
    syllable: str = ""
    lyric: str = ""           # OpenUtau lyric as written into the MIDI (hint added later by the stress stage)


@dataclass
class Song:
    name: str
    lang: str
    spec: Spec                # transposed and time-shifted copy, bars include intro/outro (for MusicXML)
    transpose: int
    intro_q: float            # quarters added in front of the draft
    outro_q: float            # quarters added after the draft
    end_q: float
    vocal: list[VNote]
    words: list[Word]
    chords: list[Chord]
    rh_melody: list[tuple[float, int, float]]   # (onset, pitch, dur): instrumental melody for the right hand
    line_spans: list[tuple[float, float]]       # (first onset, last end) per lyric line
    form: dict


def lyric_words(lyrics) -> list[Word]:
    """Words from the lyric file in order, with display text, syllables and the '+' syllable."""
    flat = []
    for li, line in enumerate(lyrics.lines):
        for w in line:
            flat.append((li, w))
    out = []
    for i, (li, w) in enumerate(flat):
        parts = [p for p in w.split("-") if p]
        stress = next((k for k, p in enumerate(parts) if "+" in p), None)
        text = w.replace("+", "").replace("-", "").lower()
        out.append(Word(i, text, w, [norm(p) for p in parts], stress, li))
    return out


def build_vocal(spec: Spec, words: list[Word], breaths: bool = True) -> list[VNote]:
    """Vocal note events with OpenUtau lyrics. Requires an aligned draft (sidecar tokens = lyric syllables)."""
    toks = syllable_tokens(spec)
    syl = spec.lyrics.syllables
    if len(toks) != len(syl):
        raise ValueError(f"draft not aligned: {len(toks)} sung syllables vs {len(syl)} lyric syllables")
    for (t, _, _), s in zip(toks, syl):
        if t != s.text:
            raise ValueError(f"sidecar syllable {t!r} != lyric syllable {s.text!r}")
    first_of = {}
    for (_, n0, ns), s in zip(toks, syl):
        for j, n in enumerate(ns):
            first_of[id(n)] = (s, j)
    vocal: list[VNote] = []
    seen_words = set()
    for n in spec.notes:
        s, j = first_of[id(n)]
        w = words[s.word]
        if j > 0:
            kind, lyric = "melisma", "+~"
        elif s.word not in seen_words:
            kind, lyric = "word", w.text
            seen_words.add(s.word)
        else:
            kind, lyric = "cont", "+"
        vocal.append(VNote(n.onset, n.dur, n.pitch, kind, s.word, n.line, s.text, lyric))
    if breaths:
        out: list[VNote] = []
        prev_end = 0.0
        for k, v in enumerate(vocal):
            rest = v.onset - prev_end
            new_line = k == 0 or v.line != vocal[k - 1].line
            starts_phrase = v.kind == "word" and (new_line or rest >= 1.0)
            if starts_phrase and rest >= BREATH_MIN_REST_Q - 1e-9:
                d = min(BREATH_MAX_Q, rest)
                out.append(VNote(v.onset - d, d, v.pitch, "breath", lyric="AP"))
            elif starts_phrase and new_line and k > 0 and rest < 1e-9:
                # Lines joined with no rest: a singer breathes by shortening the held line end. Steal an eighth
                # from a line end of two beats or more, a sixteenth from one of one beat or more.
                p = out[-1]
                steal = BREATH_MAX_Q if p.dur >= 2.0 - 1e-9 else 0.25 if p.dur >= 1.0 - 1e-9 else 0.0
                if steal:
                    p.dur -= steal
                    out.append(VNote(v.onset - steal, steal, v.pitch, "breath", lyric="AP"))
            out.append(v)
            prev_end = v.onset + v.dur
        vocal = out
    for i, v in enumerate(vocal):
        if v.word >= 0:
            words[v.word].notes.append(i)
    return vocal


def _shift_spec(spec: Spec, semis: int, dt: float, bars_before: int, bars_after: int, key: str,
                extra_chords: list[Chord]) -> Spec:
    """The draft moved by `semis` and `dt`; `key` is the ABC-style display key of the result (`Spec.key`). Built with
    dataclasses.replace so every other field rides along (F5)."""
    meter = spec.bars[0][2]
    blen = spec.bars[0][1]
    bars = [(i * blen, blen, meter) for i in range(bars_before)]
    bars += [(s + dt, l, m) for s, l, m in spec.bars]
    end = bars[-1][0] + bars[-1][1]
    last = spec.bars[-1][1]   # the outro keeps the last bar's meter
    bars += [(end + i * last, last, spec.bars[-1][2]) for i in range(bars_after)]
    notes = [Note(n.onset + dt, n.pitch + semis, n.dur, n.token, n.line) for n in spec.notes]
    chords = sorted([transpose_chord(c, semis, spec.key_at(c.time).transposed(semis), dt) for c in spec.chords]
                    + extra_chords, key=lambda c: c.time)
    keys = [(0.0 if i == 0 else t + dt, k.transposed(semis)) for i, (t, k) in enumerate(spec.keys)]
    return replace(spec, bpm=spec.bpm, key=key, bars=bars, notes=notes, chords=chords,
                   sections=[(t + dt, lab) for t, lab in spec.sections], keys=keys,
                   abc_keys=[(0.0 if i == 0 else t + dt, k.abc_key()) for i, (t, k) in enumerate(keys)],
                   meter_groups=[(0.0 if i == 0 else t + dt, g) for i, (t, g) in enumerate(spec.meter_groups)],
                   timing=[(o + Fraction(dt).limit_denominator(10 ** 6), d) for o, d in spec.timing],
                   abc_timing=[(o + dt, d) for o, d in spec.abc_timing])


def build_song(spec: Spec, breaths: bool = True, transpose: int | None = None,
               tessitura: int | None = TESSITURA_MEDIAN, accomp_rule: str | None = None) -> Song:
    """accomp_rule: the left-hand voicing rule accomp.left_hand applies ("v1" | "v2"), kept in song.form; None =
    "v1" with the v1 key rule (tessitura None), else "v2"."""
    if spec.lyrics is None or not all(n.token for n in spec.notes):
        raise ValueError("draft has no aligned lyric sidecar")
    for _, _, (n, d) in spec.bars:   # any meter meter.Metre takes (the electro texture still needs 4/4)
        try:
            Metre(f"{n}/{d}")
        except ValueError as e:
            raise ValueError(f"draft meter {n}/{d}: {e}") from e
    semis = choose_transpose([n.pitch for n in spec.notes], target_median=tessitura) if transpose is None else transpose
    if accomp_rule not in (None, "v1", "v2"):
        raise ValueError(f"accomp_rule {accomp_rule!r}: expected v1 or v2")
    k0 = spec.key_at(0)
    kt = transpose_key(k0, semis)
    key = kt.abc_key()          # Spec.key of the result: the ABC K: string, as before
    ins = [(float(t), int(p) + semis, float(d)) for t, p, d in abc_native.parse_abc(spec.abc_text).voices["Ins"].notes]
    draft_end = spec.bars[-1][0] + spec.bars[-1][1]
    first_on = spec.notes[0].onset
    last_end = spec.notes[-1].onset + spec.notes[-1].dur
    blen = spec.bars[0][1]          # the intro bars keep the first bar's meter
    blen_end = spec.bars[-1][1]     # the outro bars the last bar's
    form = {"draft_bars": len(spec.bars), "draft_quarters": draft_end, "transpose_semitones": semis,
            "accomp_rule": accomp_rule or ("v1" if tessitura is None else "v2"),
            "key": f"{k0} -> {kt}", "vocal_range": [min(n.pitch for n in spec.notes) + semis,
                                                         max(n.pitch for n in spec.notes) + semis]}
    need_intro = first_on < 2 * blen - 1e-9      # less than two bars before the voice enters
    need_outro = draft_end - last_end < blen_end - 1e-9  # less than one bar after the voice ends
    bars_before = 2 if need_intro else 0
    bars_after = 2 if need_outro else 0
    dt = bars_before * blen
    extra: list[Chord] = []
    rh = [(t + dt, p, d) for t, p, d in ins]
    if need_intro:
        # Intro: the last two bars of the song (chords and melody) played by the piano, the melody an octave up
        # when that stays under C6. A song's closing line is the conventional piano intro of a ballad. When no
        # sung note starts in the last two bars (a line that rests at its end: the blues call and response), the
        # last two bars that have one are quoted (final review I1).
        q1 = draft_end
        last_on = spec.notes[-1].onset if spec.notes else None
        if last_on is not None and last_on < draft_end - 2 * blen - 1e-9:
            b = next(b for b in spec.bars if b[0] - 1e-9 <= last_on < b[0] + b[1] - 1e-9)
            q1 = b[0] + b[1]
        q0 = q1 - 2 * blen
        for c in spec.chords:
            if q0 - 1e-9 <= c.time < q1 - 1e-9:
                extra.append(transpose_chord(c, semis, spec.key_at(c.time).transposed(semis), -q0))
        act = spec.chord_at(q0)
        if act is not None and not any(abs(c.time) < 1e-9 for c in extra):
            extra.append(transpose_chord(act, semis, spec.key_at(act.time).transposed(semis), -act.time))
        quote = [(n.onset - q0, n.pitch + semis, min(n.dur, q1 - n.onset)) for n in spec.notes
                 if q0 - 1e-9 <= n.onset < q1 - 1e-9]
        if quote:
            up = 12 if max(p for _, p, _ in quote) + 12 <= 84 else 0
            rh += [(t, p + up, d) for t, p, d in quote]
            where = "the last 2 bars" if q1 == draft_end else f"bars {q0 / blen + 1:g}-{q1 / blen:g}"
            form["intro"] = f"2 bars added: {where} of the draft quoted by the piano (melody +{up} semitones)"
        else:   # nothing sung at all to quote: the chords alone
            form["intro"] = "2 bars added: the last 2 bars' chords, no melody"
    else:
        form["intro"] = f"the draft's own intro ({first_on / blen:g} bars before the voice)"
    if need_outro:
        e = draft_end + dt
        ke = spec.key_at(draft_end).transposed(semis)    # the key the song ends in
        tonic = ke.tonic + ("m" if ke.is_minor_third else "")
        from scripts.music_spec.styles import get_style
        plan = get_style(spec.style).outro.get(ke.mode) if spec.style else None
        if plan:    # the style's own outro chords (final review I2): blues IV7 - I7, jazz sevenths
            names = [_name(name_pc(ke.tonic) + st, ke) + q for st, q in plan]
            extra.append(parse_chord(e, names[0]))
            extra.append(parse_chord(e + blen_end, names[1]))
            form["outro"] = f"2 bars added: {names[0]} - {names[1]} (the style's outro, {ke}), final chord held"
        elif ke.mode in ("major", "minor"):
            iv = _name(name_pc(ke.tonic) + 5, ke) + ("m7" if ke.mode == "minor" else "maj7")
            extra.append(parse_chord(e, iv))
            extra.append(parse_chord(e + blen_end, tonic))
            form["outro"] = f"2 bars added: IV - I ({iv} - {ke}), final chord held"
        else:   # a mode: the tonic chord held two bars
            extra.append(parse_chord(e, tonic))
            extra.append(parse_chord(e + blen_end, tonic))
            form["outro"] = f"2 bars added: the tonic {tonic} held ({ke})"
    else:
        form["outro"] = f"the draft's own ending ({(draft_end - last_end) / blen_end:.2f} bars after the voice)"
    song_spec = _shift_spec(spec, semis, dt, bars_before, bars_after, key, extra)
    end_q = song_spec.bars[-1][0] + song_spec.bars[-1][1]
    words = lyric_words(spec.lyrics)
    vocal = build_vocal(song_spec, words, breaths)
    spans = {}
    for v in vocal:
        if v.line >= 0:
            a, b = spans.get(v.line, (v.onset, v.onset + v.dur))
            spans[v.line] = (min(a, v.onset), max(b, v.onset + v.dur))
    form.update({"intro_quarters": dt, "outro_quarters": bars_after * blen_end, "song_quarters": end_q,
                 "bars": len(song_spec.bars), "lines": len(spans), "rh_melody_notes": len(rh)})
    return Song(spec.name, spec.lyrics.lang, song_spec, semis, dt, bars_after * blen_end, end_q, vocal, words,
                song_spec.chords, sorted(rh), [spans[k] for k in sorted(spans)], form)


def write_musicxml(song: Song, path) -> tuple[list[str], list[str]]:
    """MusicXML of the rendered form (notation artifact; the renders use MIDI). Returns (round-trip problems, which
    the score stage raises on; chord-reading differences, which it only reports in score.json)."""
    from scripts.music_spec.to_musicxml import check_roundtrip, roundtrip_readings, to_score
    to_score(song.spec).write("musicxml", fp=str(path))
    return check_roundtrip(song.spec, path), roundtrip_readings(song.spec, path)


def ru_vowel_letters(syllable: str) -> list[str]:
    return [ch for ch in syllable if ch in RU_VOWELS]
