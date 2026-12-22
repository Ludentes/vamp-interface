"""Staged song drafting: the composer's order of work, each stage a small artifact checked before the next.

Why: drafting in one pass, note by note, gave melodies Kirill heard as "a collection of words"
(docs/research/2026-12-20-melody-grading-prior-art.md). A composer works top-down: form, then the harmonic
route planned from its cadences, then a skeleton of structural notes, then the rhythm of the words, then the
surface. TeleMelody (lyrics -> rhythm -> template of key, chords and cadences -> melody) and MusicFrameworks
work the same way. Rules come from docs/research/sources/2026-12-20-music-theory-basics/notes-motion.md and
the lyric-melody prior art (ReLyMe, ROC, Pattison, Nichols 2009).

Stages (JSON, one entry per lyric line):
    plan      {"meter", "meter_groups"?, "key", "bpm", "climax_line", "lines": [{"bars", "group", "key"?}]}   key: any
              harmony.parse_key form (Eb, Cm, F dorian); a line's "key" (first line of a section only) changes key
    harmony   {"lines": [{"chords": "Eb Cm | Bb7 Eb", "cadence": "PAC|IAC|HC|DC|PC"}]}
    skeleton  {"lines": [{"notes": "G4 F4 | Eb4 D4"}]}        one structural note per chord symbol
    rhythm    {"lines": [{"rhythm": "3 1 2 2 | 1.5 0.5 4 ~2"}]}  eighths; "~n" rest; "_n" melisma slot; 2/3, 4/3, 1/3
              triplets (a triplet group starts on a beat or a division and fills it)
    surface   {"lines": [{"pitches": "G4 F4 Eb4 ..."}]}       one pitch per note slot (syllables and melismas)
    style     optional top-level name of a Style profile (default "common_practice"): chord menu, cadences,
              which notes count as chord tones, tendency-tone rules and numeric limits all come from it.
Groups: lines with the same letter share a melody ("A"); a primed letter ("A'") is the same melody with a
different last bar (a period: same start, the first phrase ends open, the second ends home).

`validate_<stage>(facts, artifacts)` returns a list of plain-language violations; empty means pass.
`assemble(facts, artifacts)` writes the lead sheet for compose.py.
"""
from __future__ import annotations

import math
import functools
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .harmony import _semitones as m21_interval
from .harmony import (KeySpec, analyse, name_pc, nonchord_type, note_role, outer_voice_motion, parse_key,
                      unconfirmed_message)
from .lyrics import load_lyrics, norm
from .spec import parse_chord
from .meter import Metre, felt_position  # noqa: F401  (felt_position re-exported: callers import it from staged)
from .styles import (COMMON_PRACTICE, STYLES, TEMPLATES, Cadence, Style, Template, chord_quality,  # noqa: F401
                     style_of, unknown_style)  # (re-exported: callers import these names from staged)

MIN_SYLLABLE_S = COMMON_PRACTICE.min_syllable_s  # the common-practice floor; each style has min_syllable_s
MAX_BREATHLESS_S = 10.0  # = score_spec.MAX_BREATHLESS_S

REPO = Path(__file__).resolve().parents[2]


@dataclass
class Line:
    index: int
    section: str
    tokens: list[str]       # syllables as sung (compose tokens)
    stressed: list[bool]
    word: list[int]         # word index per syllable
    function_word: list[bool]  # an unstressed monosyllable (the, and, в, и)
    end_punct: str          # "." "," "?" "!" or "" (from the raw lyric line)

    @property
    def pattern(self) -> str:
        return "".join("/" if s else "x" for s in self.stressed)


def facts(lyrics_path: str | Path) -> list[Line]:
    lyr = load_lyrics(lyrics_path)
    raw = [l for l in (x.strip() for x in Path(lyrics_path).read_text(encoding="utf-8").splitlines())
           if l and not l.startswith(("#", "lang:", "[")) and re.search(r"\w", l)]
    if len(raw) != len(lyr.lines):
        raise ValueError(f"{lyrics_path}: {len(raw)} text lines but {len(lyr.lines)} lyric lines; "
                         "cannot attach end punctuation")
    out = []
    for i in range(len(lyr.lines)):
        ss = lyr.line_syllables(i)
        words = [s.word for s in ss]
        end = re.sub(r"[»\"'\s—–-]+$", "", raw[i]) if i < len(raw) else ""
        out.append(Line(i, lyr.section_of_line(i), [norm(s.text) for s in ss], [s.stressed for s in ss], words,
                        [not s.poly and not s.stressed for s in ss], end[-1] if end and end[-1] in ".,?!:;" else ""))
    return out


def similar_lines(lines: list[Line]) -> list[tuple[int, int]]:
    """Pairs of lines whose syllable counts are within one and whose stress patterns mostly agree:
    candidates to share a melody (ROC's structure rule, Pattison's parallel lines)."""
    pairs = []
    for a in lines:
        for b in lines[a.index + 1:]:
            n = min(len(a.pattern), len(b.pattern))
            same = sum(x == y for x, y in zip(a.pattern, b.pattern)) / max(len(a.pattern), len(b.pattern))
            if abs(len(a.pattern) - len(b.pattern)) <= 1 and same >= 0.75 and n:
                pairs.append((a.index, b.index))
    return pairs


def midi(name: str) -> int:
    m = re.fullmatch(r"([A-Ga-g](?:#|b)?)(-?\d)", name.strip())
    if not m:
        raise ValueError(f"not a pitch: {name!r} (write like Eb4, F#5, C4)")
    letter = m.group(1)[0].upper() + m.group(1)[1:]
    natural = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[letter[0]]
    alter = {"#": 1, "b": -1}.get(letter[1:], 0)
    return 12 * (int(m.group(2)) + 1) + natural + alter   # Cb4 = 59, B#3 = 60 (the octave follows the letter)


def base(group: str) -> str:
    return group.rstrip("'")


def line_key(a: dict, i: int) -> KeySpec:
    """The declared key of line i (0-based): the plan's key, changed by the last line up to i that carries one."""
    p = a["plan"]
    k = p["key"]
    for l in p.get("lines", [])[: i + 1]:
        if l.get("key") is not None:
            k = l["key"]
    return parse_key(str(k))


def scale_degree(key: KeySpec, midi_pitch: int) -> int | None:
    """The scale degree of a pitch for the skeleton's cadence check (harmony.KeySpec.degree): d when unaltered, 7
    for a minor key's raised leading tone; None for any other chromatic note (the old table's rule)."""
    d, alt = key.degree(midi_pitch)
    return d if alt == 0 or (key.is_minor_third and d == 7 and alt == 1) else None


def climax(p: dict) -> int:
    """climax_line is 1-based, like every line number the stages and their messages use."""
    return p["climax_line"] - 1


def bar_8ths(meter: str) -> float:
    """The bar length in eighths (the stages' unit)."""
    return float(2 * Metre(meter).bar_quarters)


def beat_8ths(meter: str, groups: str | None = None) -> float:
    """The first beat's length in eighths (3 in 6/8 and 12/8, else 2 in the five old plan meters)."""
    return float(2 * Metre(meter, groups).beat0)


def plan_metre(p: dict) -> Metre:
    """The plan's meter with its optional beat grouping (`meter_groups`, e.g. "3+2")."""
    return Metre(p["meter"], p.get("meter_groups"))


def felt_8ths(onset: float, next_onset: float | None, meter: str, st: Style, groups: str | None = None) -> float:
    """meter.felt_position in eighths."""
    return 2 * felt_position(onset / 2, None if next_onset is None else next_onset / 2, meter, st, groups)


def min_eighths(n_syllables: int) -> float:
    """The shortest line the rhythm rules allow: at most 20 % of notes under an eighth (counted at a sixteenth),
    the rest at least an eighth, and the last syllable held with its breath for 3 eighths."""
    n = max(0, n_syllables - 1)
    return 0.8 * n + 0.2 * n * 0.5 + 3


def bars_of(text: str) -> list[list[str]]:
    return [b.split() for b in text.split("|")]


# ---- stage validators -----------------------------------------------------------------------------

def ending(lines: list[Line], i: int) -> str:
    """How a line must end, from its punctuation and place: the song's last line closes for good; a full stop or
    a section end closes; a comma, colon, question or nothing stays open (the period: question, then answer)."""
    if i == len(lines) - 1:
        return "ends the song"
    # end_punct is "" for a line without punctuation, and "" in ".!;" is True: test it explicitly (final_v3 review)
    if (lines[i].end_punct and lines[i].end_punct in ".!;") or i in ends_of_sections(lines):
        return "closes"
    return "stays open"


def validate_plan(lines: list[Line], a: dict) -> list[str]:
    p, v = a["plan"], []
    if a.get("style", COMMON_PRACTICE.name) not in STYLES:
        return [unknown_style(a.get("style"))]
    st = style_of(a)
    in_style = "" if st.name == COMMON_PRACTICE.name else f" in the {st.name} style"
    groups = p.get("meter_groups")
    meter_ok = p.get("meter") in st.meters and (groups is None or groups in st.meter_groups.get(p["meter"], ()))
    if not meter_ok:
        listed = "; ".join(f"{m} as {' or '.join(gs)}" for m, gs in sorted(st.meter_groups.items()))
        v.append(f"meter must be one of {sorted(st.meters)}" + (f" (groupings: {listed})" if listed else "")
                 + in_style)
    try:
        k = parse_key(str(p.get("key")))
        if k.mode not in st.modes:
            v.append(f"key {p.get('key')!r}: {_mode_message(k, st)}")
    except Exception:
        v.append(f"key {p.get('key')!r} is not a key name like Eb or Cm")
    for i, l in enumerate(p.get("lines", [])):
        if l.get("key") is None:
            continue
        try:
            k = parse_key(str(l["key"]))
            if k.mode not in st.modes:
                v.append(f"line {i + 1}: key {l['key']!r}: {_mode_message(k, st)}")
        except Exception:
            v.append(f"line {i + 1}: key {l['key']!r} is not a key name like Eb, Cm or F dorian")
        if 0 < i < len(lines) and lines[i - 1].section == lines[i].section:
            v.append(f"line {i + 1}: a key change goes at a section start (the first line of a section), not "
                     f"inside the {lines[i].section}")
    lo, hi = st.bpm_range
    if not isinstance(p.get("bpm"), (int, float)) or not lo <= p["bpm"] <= hi:
        v.append(f"bpm must be {lo:g}-{hi:g}{in_style}")
    if p.get("template", "free") not in st.form.templates or p.get("template", "free") not in TEMPLATES:
        v.append(f"template must be one of {sorted(st.form.templates)} in the {st.name} style")
    L = p.get("lines", [])
    if len(L) != len(lines):
        return v + [f"plan has {len(L)} lines, the lyrics have {len(lines)}"]
    for i, l in enumerate(L):
        lo_bars, hi_bars = st.form.bars_per_line
        if not isinstance(l.get("bars"), int) or not lo_bars <= l["bars"] <= hi_bars:
            v.append(f"line {i + 1}: bars must be a whole number {lo_bars}-{hi_bars}")
        if not re.fullmatch(r"[A-Z]'*", str(l.get("group", ""))):
            v.append(f"line {i + 1}: group must be a capital letter, optionally primed (A, A', B)")
        elif meter_ok and isinstance(l.get("bars"), int) and \
                l["bars"] * bar_8ths(p["meter"]) < min_eighths(len(lines[i].tokens)):
            v.append(f"line {i + 1}: {len(lines[i].tokens)} syllables do not fit in {l['bars']} bar(s) of "
                     f"{p['meter']} (at least {min_eighths(len(lines[i].tokens)):g} eighths with a held line end); "
                     "give it more bars")
        elif meter_ok and isinstance(l.get("bars"), int) and \
                not rhythm_feasible(tuple(lines[i].stressed), p["meter"], l["bars"], st.syncopation.max_equal_run,
                                    st.stress_on_beat, st.syncopation.max_short_share,
                                    tuple(st.syncopation.push_offsets), groups=groups):
            v.append(f"line {i + 1}: no rhythm in {l['bars']} bar(s) of {p['meter']} puts its stresses on beats "
                     "with varied note lengths; give it more bars")
    v += _form_violations(L, a, st)
    if not v and st.syncopation.push_offsets:
        # the song's push cap (validate_rhythm) bounds the plan too: count the pushes each line cannot do without
        sr = st.syncopation
        need = {i: min_pushes(tuple(lines[i].stressed), p["meter"], l["bars"], sr.max_equal_run, st.stress_on_beat,
                              sr.max_short_share, tuple(sr.push_offsets), groups) for i, l in enumerate(L)}
        need = {i: m for i, m in need.items() if m}
        n_stressed = sum(sum(ln.stressed) for ln in lines)
        if n_stressed and sum(need.values()) / n_stressed > st.syncopation.max_push_share + 1e-9:
            v.append(f"the plan needs at least {sum(need.values())} of {n_stressed} stressed syllables pushed "
                     f"({100 * sum(need.values()) / n_stressed:.0f} %): lines "
                     + ", ".join(f"{i + 1} ({m})" for i, m in sorted(need.items()))
                     + f" fit their bars only with pushes, and the {st.name} style allows at most "
                     f"{100 * st.syncopation.max_push_share:.0f} % per song; give those lines more bars")
    if v:
        return v
    if st.section_bars_multiple > 1:
        sections: list[tuple[str, list[int]]] = []  # consecutive lines of one section form a block
        for i, ln in enumerate(lines):
            if not sections or lines[i - 1].section != ln.section:
                sections.append((ln.section, []))
            sections[-1][1].append(i)
        for name, idx in sections:
            bars = sum(L[i]["bars"] for i in idx)
            if bars % st.section_bars_multiple:
                v.append(f"the {name} (lines {idx[0] + 1}-{idx[-1] + 1}) has {bars} bars; in the {st.name} style a "
                         f"section's bars are a multiple of {st.section_bars_multiple}")
    for i, l in enumerate(L):
        for j in range(i):
            if base(L[j]["group"]) == base(l["group"]):
                if L[j]["bars"] != l["bars"]:
                    v.append(f"lines {j + 1} and {i + 1} share melody {base(l['group'])} but have different bar counts")
                same_close = st.refrain_shares_music and lines[i].tokens == lines[j].tokens   # the refrain rule wins
                if L[j]["group"] == l["group"] and ending(lines, j) != ending(lines, i) and not same_close:
                    v.append(f"lines {j + 1} and {i + 1} are the same melody {l['group']} but end differently "
                             f"(line {j + 1} {ending(lines, j)}, line {i + 1} {ending(lines, i)}): the same melody "
                             f"must end the same way, so mark line {i + 1} as a variant ({l['group']}')")
                if abs(len(lines[i].tokens) - len(lines[j].tokens)) > 3:
                    v.append(f"lines {j + 1} and {i + 1} share melody {base(l['group'])} but have "
                             f"{len(lines[j].tokens)} and {len(lines[i].tokens)} syllables: too different to share")
    if st.refrain_shares_music:
        for i in range(len(L)):
            for j in range(i):
                if lines[i].tokens == lines[j].tokens and L[i].get("group") != L[j].get("group"):
                    v.append(f"lines {j + 1} and {i + 1} have the same words (a refrain): give them the same melody "
                             f"letter ({L[j].get('group')}), unprimed, so they sing the same notes and rhythm")
    # verse and chorus usually contrast, so only same-section partners count. Each parallel line shares its melody
    # with at least one partner, not with all of them: a 4-line verse may be A B A B' as well as A A' A A'
    # (a 24-line song with one melody per section was the only legal plan before; final_v3 review).
    partners: dict[int, list[int]] = {}
    for i, j in similar_lines(lines):
        if lines[i].section == lines[j].section:
            partners.setdefault(i, []).append(j)
            partners.setdefault(j, []).append(i)
    for i in sorted(partners):
        if not any(base(L[i]["group"]) == base(L[j]["group"]) for j in partners[i]):
            others = sorted(partners[i])
            shown = ", ".join(str(j + 1) for j in others[:6]) + (", ..." if len(others) > 6 else "")
            v.append(f"line {i + 1} has the syllable pattern {lines[i].pattern}, matched by lines {shown}, but "
                     "shares a melody with none of them: parallel lines should share a melody (use the letter of "
                     "one of them, or a primed variant)")
    if len({base(l["group"]) for l in L}) == len(L):
        v.append("no two lines share a melody: a song repeats its melodic phrases")
    c = p.get("climax_line")
    if not isinstance(c, int) or not 1 <= c <= len(lines):
        v.append(f"climax_line must be a line number 1-{len(lines)}")
    return v


def plan_template(a: dict) -> Template | None:
    """The plan's form template when it is a known, non-free one (None for free or unknown: validate_plan names an
    unknown one)."""
    t = TEMPLATES.get(a["plan"].get("template", "free"))
    ok = t is not None and t.lines and t.name in style_of(a).form.templates
    return t if ok else None


def chorus_template(a: dict) -> Template | None:
    """plan_template, when the plan's lines are whole choruses of it (else the plan stage reports the mismatch)."""
    t = plan_template(a)
    return t if t is not None and len(a["plan"].get("lines", [])) % len(t.lines) == 0 else None


_ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII")
_MAJOR_STEPS = (0, 2, 4, 5, 7, 9, 11)


def _form_violations(L: list[dict], a: dict, st: Style) -> list[str]:
    """Template bars, groups and section keys; declared phrase types (period, sentence)."""
    v, t = [], plan_template(a)
    if t is not None and t.name in st.form.templates:
        n = len(t.lines)
        if len(L) % n:
            v.append(f"the {t.name} template has {n} lines a chorus; the plan has {len(L)} lines")
        else:
            for i, l in enumerate(L):
                if l.get("bars") != t.lines[i % n]:
                    v.append(f"line {i + 1}: the {t.name} template gives this line {t.lines[i % n]} bars")
            for c0 in range(0, len(L), n):
                gs = [base(str(L[c0 + k].get("group", ""))) for k in range(n)]
                if any((gs[x] == gs[y]) != (t.groups[x] == t.groups[y]) for x in range(n) for y in range(n)):
                    v.append(f"lines {c0 + 1}-{c0 + n}: the {t.name} template groups its lines "
                             f"{' '.join(t.groups)}")
            home = parse_key(str(a["plan"]["key"])) if _parses(a["plan"].get("key")) else None
            for i, l in enumerate(L):
                if l.get("key") is None:
                    continue
                allowed = t.section_keys.get(i % n)
                if home is not None and _parses(l["key"]) and parse_key(str(l["key"])) == home:
                    continue   # a return to the home key after a section in another key
                if allowed is None:
                    where = ", ".join(str(k + 1) for k in sorted(t.section_keys)) or "none"
                    v.append(f"line {i + 1}: the {t.name} template changes key only on its line(s) {where}")
                elif allowed != "any" and home is not None and _parses(l["key"]):
                    want = (name_pc(home.tonic) + _MAJOR_STEPS[_ROMAN.index(allowed.lstrip("b#").upper())]
                            - allowed.count("b") + allowed.count("#")) % 12
                    if name_pc(parse_key(str(l["key"])).tonic) != want:
                        v.append(f"line {i + 1}: the {t.name} template's key change here goes to {allowed}")
    for i, l in enumerate(L):
        ph = l.get("phrase")
        if ph is None:
            continue
        if ph not in st.form.phrase_types:
            v.append(f"line {i + 1}: phrase must be one of {sorted(st.form.phrase_types)} in the {st.name} style")
            continue
        g = [str(x.get("group", "")) for x in L[i:i + 3]]
        b = [x.get("bars") for x in L[i:i + 3]]
        if ph == "sentence":   # 1 + 1 + 2 bars (or in proportion): a a' b
            if len(b) < 3 or not (b[0] == b[1] and b[2] == 2 * b[0]):
                v.append(f"line {i + 1}: a sentence is three lines of 1 + 1 + 2 bars (or in that proportion); "
                         f"lines {i + 1}-{i + len(b)} have {b}")
            elif not (base(g[0]) == base(g[1]) and base(g[2]) != base(g[0])):
                v.append(f"line {i + 1}: a sentence is a a' b: the first two lines share a melody (the second may "
                         f"be primed), the third is new; the groups are {' '.join(g)}")
        elif ph == "period":   # A then A' of the same length
            if len(b) < 2 or not (base(g[0]) == base(g[1]) and g[0] != g[1] and b[0] == b[1]):
                v.append(f"line {i + 1}: a period is A then A' (the same melody, the second line a primed variant "
                         "of the same length)")
    return v


def _parses(key) -> bool:
    try:
        parse_key(str(key))
        return True
    except Exception:  # noqa: BLE001
        return False


_NUMERAL_LOWER = frozenset({"m", "m7", "m6", "mmaj7", "dim", "dim7", "hdim7"})
_SUFFIX = {"dom": "7", "m7": "7", "hdim7": "ø7", "dim7": "°7", "dim": "°", "aug": "+", "mmaj7": "(maj7)"}


def template_figure(r) -> str:
    """A reading's Roman figure from its root and quality alone (a template's degree: C7 in C is I7 whatever its
    reading in context, V7/IV included)."""
    num = _ROMAN[r.degree - 1]
    num = num.lower() if r.quality in _NUMERAL_LOWER else num
    acc = {-2: "bb", -1: "b", 1: "#", 2: "##"}.get(r.alteration, "")
    return acc + num + _SUFFIX.get(r.quality, "maj7" if r.seventh else "")


def _mode_message(k: KeySpec, st: Style) -> str:
    return f"mode {k.mode} is not among the {st.name} style's modes {sorted(st.modes)}"


_COUNT = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def _per_bar_message(st: Style) -> str:
    """Today's "one or two chords per bar" for (1, 2); other ranges in the same words."""
    lo, hi = st.harmonic_rhythm.per_bar
    w = lambda n: _COUNT.get(n, str(n))  # noqa: E731
    if lo == 0:
        return f"at most {w(hi)} chords per bar (an empty bar holds the chord before it)"
    return f"{w(lo)} or {w(hi)} chords per bar" if hi == lo + 1 else f"{w(lo)} to {w(hi)} chords per bar"


def off_beat_changes(bars: list[list[str]], p: dict) -> list[int]:
    """Bars (0-based) whose chords split the bar off its beats: a bar's chords divide it evenly; two chords split it
    in halves (today's format, always allowed); more must each fall where the plan's meter has a beat (weight 0.5+)."""
    metre, bar = plan_metre(p), bar_8ths(p["meter"])
    return [b for b, chords in enumerate(bars) if len(chords) > 2
            and any(metre.weight(k * bar / len(chords) / 2) < 0.5 for k in range(len(chords)))]


def line_progression(a: dict, i: int):
    """harmony's reading of line i's chords in the line's key, the next line's first chord confirming the last."""
    H = a["harmony"]["lines"]
    syms = [s for b in bars_of(H[i]["chords"]) for s in b]
    return analyse(syms, line_key(a, i), style_of(a), _next_symbol(H, i))


def validate_harmony(lines: list[Line], a: dict) -> list[str]:
    p, h, v = a["plan"], a["harmony"], []
    st = style_of(a)
    H = h.get("lines", [])
    if len(H) != len(lines):
        return [f"harmony has {len(H)} lines, the lyrics have {len(lines)}"]
    first = None
    for i, (l, pl) in enumerate(zip(H, p["lines"])):
        bars = bars_of(l.get("chords", ""))
        if len(bars) != pl["bars"]:
            v.append(f"line {i + 1}: {len(bars)} bars of chords, the plan says {pl['bars']}")
            continue
        lo, hi = st.harmonic_rhythm.per_bar
        if any(not lo <= len(b) <= hi for b in bars):
            v.append(f"line {i + 1}: {_per_bar_message(st)}")
            continue
        if not bars[0]:
            v.append(f"line {i + 1}: the first bar of a line names its chord (a held bar may follow)")
            continue
        if st.harmonic_rhythm.on_beats_only and off_beat_changes(bars, p):
            v.append(f"line {i + 1}: chords change on beats; bar(s) "
                     f"{', '.join(str(b + 1) for b in off_beat_changes(bars, p))} split a bar of {p['meter']} "
                     "off its beats")
            continue
        syms = [s for b in bars for s in b]
        key = line_key(a, i)
        try:
            for sym in syms:
                parse_chord(0.0, sym)   # the grammar's own message, as before
            prog = analyse(syms, key, st, _next_symbol(H, i))
        except Exception as e:
            v.append(f"line {i + 1}: cannot read a chord symbol ({e})")
            continue
        if i == 0:
            first = prog.readings[0]
        cad = l.get("cadence")
        if cad not in st.cadences:
            v.append(f"line {i + 1}: cadence must be one of {sorted(st.cadences)}")
            continue
        # the declared cadence on harmonic arrival (Task 8, F4): Cadence.matches, never cadence_at (which would
        # read every declared IAC as a PAC); the next line's first chord confirms an applied chord at the line end
        want = st.cadences[cad]
        approach, arrival = prog.arrival(len(syms) - 1)
        if not want.matches(approach, arrival, key, prog.pre_approach(len(syms) - 1)):
            v.append(f"line {i + 1}: a {cad} needs {want.needs}; the line ends "
                     f"{syms[-2] + ' ' if len(syms) > 1 else ''}{syms[-1]}")
        t = chorus_template(a)
        if t is not None and t.degrees is not None:
            n, k0 = len(t.lines), 0
            first_bar = sum(t.lines[:i % n])
            for b, chords in enumerate(bars):
                alts = t.degrees[first_bar + b] if first_bar + b < len(t.degrees) else None
                if chords and alts and template_figure(prog.readings[k0]) not in alts:
                    v.append(f"line {i + 1}, bar {b + 1}: the {t.name} template wants {' or '.join(alts)} here, "
                             f"not {chords[0]} ({template_figure(prog.readings[k0])})")
                k0 += len(chords)
        if st.form.hypermeter and plan_template(a) is not None:
            hm = st.form.hypermeter
            j = prog.arrival_index(len(syms) - 1)
            bar_of = [b for b, chords in enumerate(bars) for _ in chords]
            pos = (sum(x["bars"] for x in p["lines"][:i]) + bar_of[j]) % hm + 1
            if pos != hm:
                v.append(f"line {i + 1}: the cadence arrives in bar {pos} of a {hm}-bar group; arrivals fall in a "
                         "group's last bar")
        if st.hold_mode:
            for r in prog.readings:
                off = _off_mode_chord_tones(r, key)
                if off:
                    v.append(f"line {i + 1}: {r.symbol} has its {off} outside {key.name}; in the {st.name} style "
                             f"the declared mode is held, so chord roots and thirds come from {key.name}")
        unconfirmed = prog.unconfirmed()
        for j in unconfirmed:
            v.append(f"line {i + 1}: " + unconfirmed_message(prog.readings[j], key))
        # the style's allow-list is allowed_kinds, never chord_menu (F7); an unconfirmed applied chord is named above
        for j, r in enumerate(prog.readings):
            if r.kind not in st.allowed_kinds and j not in unconfirmed:
                v.append(f"line {i + 1}: {r.symbol} ({r.figure}, {r.kind}) is not among the {st.name} style's "
                         "chord kinds")
        if st.voice_leading.six_four_check and prog.six_four_violations():
            v.append(f"line {i + 1}: a second-inversion chord must be cadential (I6/4 before V), passing or over a "
                     "pedal")
    if v:
        return v
    if H[-1]["cadence"] != st.final and H[-1]["cadence"] not in st.final_also:
        ends = [st.final, *sorted(st.final_also)]
        v.append(f"the last line must end with a {', '.join(ends[:-1]) + ' or ' + ends[-1] if len(ends) > 1 else ends[0]}"
                 ": the song's full stop")
    if st.open_line_required and not any(l["cadence"] in st.open_ for l in H[:-1]):
        v.append(f"no line ends open ({' or '.join(sorted(st.open_))}): without a question there is no answer, "
                 "every line sounds final")
    if st.start_on_tonic and not (first.function == "T" and first.degree == 1):
        v.append("line 1 should start on the home chord (I) to set the key")
    for i, (l, pl) in enumerate(zip(H, p["lines"])):
        refrain_of_last = st.refrain_shares_music and base(pl["group"]) == base(p["lines"][-1]["group"])
        if l["cadence"] in st.closing and lines[i].end_punct in (",",) and i not in ends_of_sections(lines) \
                and not refrain_of_last:   # a refrain that ends the song may take its final cadence
            v.append(f"line {i + 1} ends with a comma but closes with a {l['cadence']}: a comma wants an open or weaker ending")
        for j in range(i):
            if base(p["lines"][j]["group"]) == base(pl["group"]):
                a_, b_ = bars_of(H[j]["chords"]), bars_of(l["chords"])
                same = a_ == b_ if p["lines"][j]["group"] == pl["group"] else a_[:-1] == b_[:-1]
                t = chorus_template(a)
                if t is not None and j // len(t.lines) == i // len(t.lines) \
                        and (j % len(t.lines), i % len(t.lines)) in t.same_melody_new_chords:
                    same = True   # the template repeats this melody over new chords (blues AAB)
                if not same:
                    v.append(f"lines {j + 1} and {i + 1} share melody {base(pl['group'])}: their chords must match "
                             "(a primed variant may change only the last bar)")
                if p["lines"][j]["group"] == pl["group"] and H[j]["cadence"] != l["cadence"]:
                    v.append(f"lines {j + 1} and {i + 1} are the same melody {pl['group']} but end with different "
                             f"cadences ({H[j]['cadence']}, {l['cadence']}); give them the same cadence, or mark "
                             f"line {i + 1} as a variant ({pl['group']}') in a revised plan")
    return v


def _off_mode_chord_tones(r, key: KeySpec) -> str:
    """"root" / "third" / "root and third" of a reading that fall outside the key's collection ("" when none).
    The root and the third are read from the parsed chord's own spelling (a 7#9 has its major third, not the #9)."""
    root = name_pc(r.root)
    spelling = parse_chord(0.0, r.symbol).spelling
    third = next((m21_interval(n) for n in spelling if n in ("m3", "M3")), None)
    third = None if third is None else (root + third) % 12
    bad = [n for n, pc in (("root", root), ("third", third)) if pc is not None and pc not in key.pcs]
    return " and ".join(bad)


def _next_symbol(H: list[dict], i: int) -> str | None:
    """The first chord of the line after line i (None at the song's end, or when it cannot be read: that line
    reports its own symbol)."""
    if i + 1 >= len(H):
        return None
    first = bars_of(H[i + 1].get("chords", ""))[0]
    if not first:
        return None
    try:
        parse_chord(0.0, first[0])
    except Exception:  # noqa: BLE001
        return None
    return first[0]


def ends_of_sections(lines: list[Line]) -> set[int]:
    return {l.index for l in lines if l.index + 1 == len(lines) or lines[l.index + 1].section != l.section}


def validate_skeleton(lines: list[Line], a: dict) -> list[str]:
    p, h, s, v = a["plan"], a["harmony"], a["skeleton"], []
    st = style_of(a)
    S = s.get("lines", [])
    if len(S) != len(lines):
        return [f"skeleton has {len(S)} lines, the lyrics have {len(lines)}"]
    for i, (sl, hl) in enumerate(zip(S, h["lines"])):
        key, readings = line_key(a, i), line_progression(a, i).readings
        sk_bars, ch_bars = bars_of(sl.get("notes", "")), bars_of(hl["chords"])
        if [len(b) for b in sk_bars] != [len(b) for b in ch_bars]:
            v.append(f"line {i + 1}: one skeleton note per chord, bar by bar ({[len(b) for b in ch_bars]} chords per bar)")
            continue
        try:
            notes = [midi(x) for b in sk_bars for x in b]
        except ValueError as e:
            v.append(f"line {i + 1}: {e}")
            continue
        for k, (n, r) in enumerate(zip(notes, readings)):
            if note_role(n, r, key, st) not in ("chord_tone", "extension"):
                v.append(f"line {i + 1}, skeleton note {k + 1}: {sk_bars and [x for b in sk_bars for x in b][k]} "
                         f"is not in the chord {r.symbol}; structural notes are chord tones")
        steps = [abs(b - a_) for a_, b in zip(notes, notes[1:])]
        if steps and sum(x <= 4 for x in steps) / len(steps) < st.skeleton_step_share:
            v.append(f"line {i + 1}: the skeleton jumps; structural notes move mostly by step or third "
                     f"(intervals {steps})")
        if any(x > st.skeleton_max_leap for x in steps):
            v.append(f"line {i + 1}: a skeleton leap of {max(steps)} semitones (at most {st.skeleton_max_leap})")
        cad, d = hl["cadence"], scale_degree(key, notes[-1])
        want = st.cadences[cad].skeleton_degrees
        if d not in want:
            v.append(f"line {i + 1}: a {cad} line ends its skeleton on scale degree {sorted(want)}, not {d}")
        if cad == st.final and steps and steps[-1] > 2:
            v.append(f"line {i + 1}: the full cadence should reach the home note by step (from 2 or 7), "
                     f"not by a leap of {steps[-1]} semitones")
        for j in range(i):
            if base(p["lines"][j]["group"]) == base(p["lines"][i]["group"]):
                a_ = [[midi(x) for x in b] for b in bars_of(S[j]["notes"])]
                b_ = [[midi(x) for x in b] for b in sk_bars]
                same = a_ == b_ if p["lines"][j]["group"] == p["lines"][i]["group"] else a_[:-1] == b_[:-1]
                if not same:
                    v.append(f"lines {j + 1} and {i + 1} share melody {base(p['lines'][i]['group'])}: same skeleton "
                             "(a primed variant may change only the last bar)")
    if not v:
        peaks = [max(midi(x) for b in bars_of(sl["notes"]) for x in b) for sl in S]
        c = climax(p)
        same = [k for k in range(len(S)) if base(p["lines"][k]["group"]) == base(p["lines"][c]["group"])]
        if max(peaks[k] for k in same) < max(peaks):
            v.append(f"the highest skeleton note is in line {peaks.index(max(peaks)) + 1}; the plan puts the climax "
                     f"in line {c + 1}")
    return v


TRIPLETS = {"1/3": Fraction(1, 3), "2/3": Fraction(2, 3), "4/3": Fraction(4, 3)}   # eighths: a triplet
#                                                     sixteenth, eighth and quarter (written, never searched for)


def split_pickup(text: str) -> tuple[str, str]:
    """"pickup: 2 | 4 2 10" -> ("2", " 4 2 10"): the tokens sung before the line's first barline (in the previous
    line's last bar) and the rest. ("", text) without a pickup."""
    m = re.fullmatch(r"\s*pickup:([^|]*)\|(.*)", text, re.S)
    return (m.group(1), m.group(2)) if m else ("", text)


def pickup_length(text: str):
    """The pickup's length in eighths (0 without one)."""
    head, _ = split_pickup(text)
    return sum((d for _, d in parse_rhythm(head)), Fraction(0) if "/" in head else 0.0)


def parse_rhythm(text: str):
    """-> [(kind, eighths)] with kind 'n' (syllable), '_' (melisma slot) or '~' (rest). Eighths in steps of a 32nd
    (floats, as before) or a triplet 1/3, 2/3, 4/3 (exact Fractions). A leading "pickup: ... |" counts as tokens."""
    out = []
    head, body = split_pickup(text)
    for tok in (head + " " + body if head else text).replace("|", " ").split():
        kind = tok[0] if tok[0] in "_~" else "n"
        body = tok[1:] if kind != "n" else tok
        if body in TRIPLETS:
            out.append((kind, TRIPLETS[body]))
            continue
        try:
            val = float(body)
        except ValueError:
            val = -1.0
        if val <= 0 or (val * 4) != int(val * 4):
            raise ValueError(f"duration {tok!r}: eighths in steps of a 32nd (0.25), or a triplet 1/3, 2/3, 4/3")
        out.append((kind, val))
    return out


def is_tuplet(d) -> bool:
    """A duration off the 32nd grid (a triplet value)."""
    return (Fraction(d) * 4).denominator != 1


def tuplet_problems(row, metre: Metre, line: int = 1) -> list[str]:
    """A run of triplet values (rhythm_slots row: onset and duration in eighths from the line start) must start on a
    beat or a division (weight >= 0.25) and end on one, so the group fills its beat(s) exactly (design, *Triplets and
    pickups in the staged format*). A run that starts off the beat (on a division) must not cross a beat: it fills
    its division (final review, the deferred triplet-straddle item)."""
    k, bad = 0, False
    while k < len(row):
        if not is_tuplet(row[k][1]):
            k += 1
            continue
        j = k
        while j < len(row) and is_tuplet(row[j][1]):
            j += 1
        start, end = Fraction(row[k][0]), Fraction(row[j - 1][0]) + Fraction(row[j - 1][1])
        bad |= metre.weight(start / 2) < 0.25 or metre.weight(end / 2) < 0.25
        if not metre.is_beat(start / 2):        # on a division: no beat strictly inside the group
            e = math.floor(start) + 1
            while e < end:
                bad |= metre.is_beat(Fraction(e, 2))
                e += 1
        k = j
    return [f"line {line}: a triplet group must start on a beat or a division and fill it exactly"] if bad else []


def dur_text(d) -> str:
    """A rhythm or lead-sheet duration in eighths: 3, 0.5 as before; a triplet as a fraction (2/3)."""
    return str(Fraction(d)) if is_tuplet(d) else f"{d:g}"


def rhythm_slots(lines: list[Line], a: dict):
    """Per line: [(onset in eighths from the line start, dur, kind, syllable index or None)]. Exact Fractions in a
    line with triplets, floats (as before) otherwise. Pickup slots have negative onsets (the previous bar)."""
    out = []
    for i, rl in enumerate(a["rhythm"]["lines"]):
        toks = parse_rhythm(rl["rhythm"])
        exact = any(is_tuplet(d) for _, d in toks)
        t, k, row = -(Fraction(pickup_length(rl["rhythm"])) if exact else pickup_length(rl["rhythm"])), 0, []
        for kind, d in toks:
            row.append((t, d, kind, k if kind == "n" else None))
            k += kind == "n"
            t += Fraction(d) if isinstance(t, Fraction) else d
        out.append(row)
    return out


@functools.lru_cache(maxsize=None)
def rhythm_feasible(stressed: tuple, meter: str, bars: int, max_run: int, on_beat: float, max_short: float,
                    push_offsets: tuple = (), max_pushes: int | None = None, groups: str | None = None) -> bool:
    """Whether some rhythm passes validate_rhythm's word-independent rules for a line with this stress pattern:
    stresses on beats, nothing unstressed on a downbeat, few short notes, a held end, at most max_run equal
    lengths in a row (a rest ends a run). Half-eighth grid, no melismas: a sufficient search, not exhaustive
    (from the rhythm review's probe p4, exp_output/song_spec/review/repro-rhythm/).
    push_offsets (eighths, the style's): a stressed syllable between beats counts as on the beat when a beat lies
    that far after it and the syllable (with any rest after it) lasts past that beat (meter.felt_position); the
    line's last syllable may push only onto a beat inside the line, since the next line is not known here.
    max_pushes: at most this many pushed syllables in the line (None: any); a syllable held over its beat is pushed
    whether it is needed or not, so such a rhythm is then ruled out (min_pushes, the plan's song-cap check)."""
    total = int(round(2 * bars * bar_8ths(meter)))  # in half-eighths
    m = Metre(meter, groups)
    n, S = len(stressed), sum(stressed)
    max_off = max(k for k in range(S + 1) if (S - k) / S >= on_beat) if S else 0
    max_sh = max(k for k in range(n + 1) if k / n <= max_short)
    push_units = tuple(int(round(2 * d)) for d in push_offsets)

    @functools.lru_cache(maxsize=None)
    def go(k, pos, short, off, last, run, pu=0):
        w = m.weight(pos / 4)
        push = None  # half-eighths to the nearest beat this syllable may be pushed onto
        if stressed[k]:
            if w < 0.5:
                ups = [u for u in push_units if m.weight((pos + u) / 4) >= 0.5]
                push = min(ups) if ups else None
                if push is None:
                    off += 1
                    if off > max_off:
                        return False
        elif w == 1.0:
            return False
        if k == n - 1 and push is not None and pos + push >= total and off + 1 > max_off:
            return False  # the last syllable's beat would be in the next line: not a push, and no room for one more
        if max_pushes is not None and k == n - 1 and push is not None and pos + push < total \
                and pu + 1 > max_pushes:
            return False  # the last syllable is pushed onto a beat inside the line (the next line starts later)
        for d in range(1, 17):
            if pos + d > total:
                break
            r = run + 1 if d == last else 1
            sh = short + (d < 2)
            if r > max_run or sh > max_sh:
                continue
            if k == n - 1:
                if d / 2 + min((total - pos - d) / 2, 2) >= 3:
                    return True
                continue
            for rest in range(0, 9):
                if pos + d + rest >= total:
                    break
                o = off + (push is not None and d + rest <= push)  # the next syllable comes too soon: not pushed
                if o > max_off:
                    continue
                p_ = 0
                if max_pushes is not None:  # count pushes only when capped (keeps the uncapped search as before)
                    p_ = pu + (push is not None and d + rest > push)
                    if p_ > max_pushes:
                        continue
                if go(k + 1, pos + d + rest, sh, o, d if rest == 0 else 0, r if rest == 0 else 0, p_):
                    return True
        return False
    return n > 0 and any(go(0, start, 0, 0, 0, 0) for start in range(0, 9) if start < total)


def min_pushes(stressed: tuple, meter: str, bars: int, max_run: int, on_beat: float, max_short: float,
               push_offsets: tuple, groups: str | None = None) -> int | None:
    """The fewest pushed syllables any rhythm rhythm_feasible finds for the line needs (None: no rhythm at all).
    The plan stage sums it over the song against the style's max_push_share (review of the electro-swing branch:
    the plan passed lines that each relied on a push, and every rhythm then failed the song cap).
    One search over rhythm_feasible's states and moves that returns the fewest pushes instead of yes/no; equal to
    the smallest max_pushes for which rhythm_feasible holds (second review: one capped search per cap was up to
    10x slower on long, dense lines; tests/music_spec/test_electro_review2.py checks the two agree)."""
    total = int(round(2 * bars * bar_8ths(meter)))  # in half-eighths
    m = Metre(meter, groups)
    n, S = len(stressed), sum(stressed)
    if not n:
        return None
    max_off = max(k for k in range(S + 1) if (S - k) / S >= on_beat) if S else 0
    max_sh = max(k for k in range(n + 1) if k / n <= max_short)
    push_units = tuple(int(round(2 * d)) for d in push_offsets)
    INF = float("inf")

    @functools.lru_cache(maxsize=None)
    def go(k, pos, short, off, last, run):
        w = m.weight(pos / 4)
        push = None
        if stressed[k]:
            if w < 0.5:
                ups = [u for u in push_units if m.weight((pos + u) / 4) >= 0.5]
                push = min(ups) if ups else None
                if push is None:
                    off += 1
                    if off > max_off:
                        return INF
        elif w == 1.0:
            return INF
        if k == n - 1 and push is not None and pos + push >= total and off + 1 > max_off:
            return INF
        here = int(k == n - 1 and push is not None and pos + push < total)  # the last syllable pushed in the line
        best = INF
        for d in range(1, 17):
            if pos + d > total:
                break
            r = run + 1 if d == last else 1
            sh = short + (d < 2)
            if r > max_run or sh > max_sh:
                continue
            if k == n - 1:
                if d / 2 + min((total - pos - d) / 2, 2) >= 3:
                    return here
                continue
            for rest in range(0, 9):
                if pos + d + rest >= total:
                    break
                o = off + (push is not None and d + rest <= push)
                if o > max_off:
                    continue
                add = int(push is not None and d + rest > push)
                if add >= best:
                    continue
                best = min(best, add + go(k + 1, pos + d + rest, sh, o, d if rest == 0 else 0, r if rest == 0 else 0))
                if best == 0:
                    return 0
        return best
    m = min(go(0, start, 0, 0, 0, 0) for start in range(0, 9) if start < total)
    return None if m == INF else int(m)


def chord_points(meter: str, chords: str, skeleton: str):
    """-> [(chord onset in eighths from the line start, symbol, skeleton MIDI note)] for one line."""
    bar = bar_8ths(meter)
    times = [(b_i * bar + k * bar / len(b), sym) for b_i, b in enumerate(bars_of(chords)) for k, sym in enumerate(b)]
    return [(t, sym, midi(x)) for (t, sym), x in zip(times, [x for b in bars_of(skeleton) for x in b])]


def skeleton_unsingable(row, points, beat: float):
    """Whether some surface melody over this rhythm can carry the skeleton the way validate_surface asks: each
    skeleton note sung by its own note (one pitch per note) at its chord onset or within a beat of it, at most a
    quarter of them missed, and the last note carrying the last skeleton note. -> None if possible, else the
    indices of chords with no note near them (possibly empty when the chords only compete for the same notes)."""
    notes = [s for s in row if s[2] != "~"]
    if not notes or not points:
        return None
    cand = [[j for j, s in enumerate(notes) if abs(s[0] - t) <= beat + 1e-6 or s[0] <= t + 1e-6 < s[0] + s[1]]
            for t, _, _ in points]
    allowed = int(0.25 * len(points))
    fixed = {len(notes) - 1: points[-1][2]}

    def search(k, pitch, misses):
        if misses > allowed:
            return False
        if k == len(points):
            return True
        sn = points[k][2]
        last_chord = k == len(points) - 1
        for j in cand[k]:
            if pitch.get(j, sn) == sn:
                had = j in pitch
                pitch[j] = sn
                if search(k + 1, pitch, misses):
                    return True
                if not had:
                    del pitch[j]
        return False if last_chord else search(k + 1, pitch, misses + 1)
    if search(0, dict(fixed), 0):
        return None
    return [k for k, c in enumerate(cand) if not c]


def validate_rhythm(lines: list[Line], a: dict) -> list[str]:
    p, v = a["plan"], []
    R = a["rhythm"].get("lines", [])
    if len(R) != len(lines):
        return [f"rhythm has {len(R)} lines, the lyrics have {len(lines)}"]
    bar = bar_8ths(p["meter"])
    try:
        slots = rhythm_slots(lines, a)
    except ValueError as e:
        return [str(e)]
    st = style_of(a)
    pk = [pickup_length(r["rhythm"]) for r in R]   # eighths sung before each line's first barline
    pushes: list[tuple[int, str]] = []   # (line index, syllable) of every pushed stressed syllable
    n_stressed = 0
    for i, (row, L, pl) in enumerate(zip(slots, lines, p["lines"])):
        n_syl = sum(s[2] == "n" for s in row)
        if n_syl != len(L.tokens):
            v.append(f"line {i + 1}: {n_syl} syllable notes, the line has {len(L.tokens)} syllables "
                     f"({' '.join(L.tokens)})")
            continue
        if pk[i] and not st.form.pickups:
            v.append(f"line {i + 1}: pickups are not allowed in the {st.name} style")
            continue
        if pk[i] and i > 0:   # the pickup sounds in the previous line's last bar, in its closing rest
            before = 0
            for s_ in reversed(slots[i - 1]):
                if s_[2] != "~":
                    break
                before += s_[1]
            if before < pk[i] - 1e-9:
                v.append(f"line {i + 1}: the pickup needs {pk[i]:g} eighths of rest at the end of line {i}")
        total = sum(s[1] for s in row) - pk[i]
        if abs(total - pl["bars"] * bar) > 1e-6:
            v.append(f"line {i + 1}: lasts {total:g} eighths, the plan gives {pl['bars']} bars = {pl['bars'] * bar:g}")
            continue
        v += tuplet_problems(row, plan_metre(p), i + 1)
        if row[0][2] == "_" or any(x[2] == "_" and y[2] == "~" for y, x in zip(row, row[1:])):
            v.append(f"line {i + 1}: a melisma slot must follow a sung note, not open the line or follow a rest")
        syl = [s for s in row if s[2] == "n"]
        # the push rule (meter.felt_position): a stressed syllable just before a beat, held over it, is felt on
        # it. The next syllable after the line's last one is the next line's first (lines start on barlines).
        # The song's last syllable has no beat after the song to be pushed onto: the song's end stands in for the
        # next onset (review: staged and Spec weigh it alike).
        nxt_first = next((s_[0] for s_ in slots[i + 1] if s_[2] == "n"), None) if i + 1 < len(slots) else None
        after = [syl[k + 1][0] for k in range(len(syl) - 1)] + [total if i + 1 == len(slots) else
                                                                 None if nxt_first is None else total + nxt_first]
        felt = [felt_8ths(s[0], after[k], p["meter"], st, p.get("meter_groups")) if L.stressed[k] else s[0] for k, s in enumerate(syl)]
        pushed = [k for k in range(len(syl)) if felt[k] != syl[k][0]]
        n_stressed += sum(L.stressed)
        pushes += [(i, L.tokens[k]) for k in pushed]
        on_beat = [plan_metre(p).weight(f / 2) >= 0.5 for f in felt]
        stb = [on_beat[k] for k in range(len(syl)) if L.stressed[k]]
        if stb and sum(stb) / len(stb) < st.stress_on_beat:
            off = [L.tokens[k] for k in range(len(syl)) if L.stressed[k] and not on_beat[k]]
            v.append(f"line {i + 1}: stressed syllables between beats ({', '.join(off)}); stresses go on beats"
                     + (f" (pushed onto a beat, counted as on it: {', '.join(L.tokens[k] for k in pushed)})"
                        if pushed else ""))
        # an unstressed syllable must not start on a downbeat; a pushed stressed syllable held over the downbeat
        # leaves no onset there, so it meets this test
        for k, s in enumerate(syl):
            if plan_metre(p).weight(s[0] / 2) == 1.0 and not L.stressed[k]:
                what = "function word" if L.function_word[k] else "unstressed syllable"
                v.append(f"line {i + 1}: {what} '{L.tokens[k]}' on the downbeat")
        # no rest or held note inside a word (a broken phrase), long end of line
        for k in range(len(syl) - 1):
            j0 = row.index(syl[k])
            between = [s for s in row[j0 + 1:row.index(syl[k + 1])] if s[2] == "~"]
            if between and L.word[k] == L.word[k + 1]:
                v.append(f"line {i + 1}: a rest inside the word '{L.tokens[k]}{L.tokens[k + 1]}' breaks it")
        # the line's last note itself is held or followed by a breath; a melisma ending in a short note runs
        # straight into the next line (en_S1 "2 _1 _1", flagged by the phrase checker)
        last_note = [s_ for s_ in row if s_[2] != "~"][-1]
        rest_after = sum(s_[1] for s_ in row[row.index(last_note) + 1:])
        rest_after = max(0, rest_after - (pk[i + 1] if i + 1 < len(pk) else 0))   # the next line's pickup sings there
        if last_note[1] + min(rest_after, 2) < 3:
            what = "melisma" if last_note[2] == "_" else f"syllable '{L.tokens[-1]}'"
            v.append(f"line {i + 1}: the line's last note (the {what}) is short ({last_note[1]:g} eighths) with "
                     f"{rest_after:g} of rest: a line ends on a held note or a breath")
        # the scorer's singability gate G5: a syllable with its melisma lasts at least MIN_SYLLABLE_S
        bpm = p.get("bpm")
        if isinstance(bpm, (int, float)) and bpm > 0:
            sec = 30.0 / bpm  # one eighth
            for k, s_ in enumerate(syl):
                j = row.index(s_) + 1
                dur = s_[1]
                while j < len(row) and row[j][2] == "_":
                    dur, j = dur + row[j][1], j + 1
                floor = st.min_syllable_s
                if dur * sec < floor - 1e-9:
                    v.append(f"line {i + 1}: syllable '{L.tokens[k]}' lasts {dur * sec:.2f} s at {bpm:g} bpm; "
                             f"a sung syllable needs at least {floor} s ({floor / sec:.2f} eighths)")
            start = 0.0
            for x, y in zip(row, row[1:]):  # G5: no stretch longer than MAX_BREATHLESS_S without a rest
                if x[2] == "~":
                    start = y[0]
                elif (y[0] + y[1] - start) * sec > MAX_BREATHLESS_S and y[2] != "~":
                    v.append(f"line {i + 1}: more than {MAX_BREATHLESS_S:g} s without a breath; add a rest")
                    break
        short = sum(s[1] < 1 for s in row if s[2] != "~") / max(1, sum(s[2] != "~" for s in row))
        if short > st.syncopation.max_short_share:
            v.append(f"line {i + 1}: {100 * short:.0f} % of notes shorter than an eighth; real songs have few")
        run = best = 0
        prev = None
        for s_ in row:  # a rest is a breath: it ends a run of equal lengths
            if s_[2] == "~":
                prev, run = None, 0
                continue
            run = run + 1 if prev is not None and abs(prev - s_[1]) < 1e-6 else 1
            prev, best = s_[1], max(best, run)
        if best > st.syncopation.max_equal_run:
            v.append(f"line {i + 1}: {best} notes of the same length in a row; vary it (at most "
                     f"{st.syncopation.max_equal_run}): lengthen stressed syllables, shorten the ones before them, "
                     "use a dotted figure or an anticipation")
        if "skeleton" in a and "harmony" in a:
            pts = chord_points(p["meter"], a["harmony"]["lines"][i]["chords"], a["skeleton"]["lines"][i]["notes"])
            bad = skeleton_unsingable(row, pts, beat_8ths(p["meter"], p.get("meter_groups")))
            if bad is not None:
                where = ", ".join(f"{sym} at eighth {t:g}" for k, (t, sym, _) in enumerate(pts) if k in bad)
                v.append(f"line {i + 1}: the skeleton cannot be sung on this rhythm: each chord needs its own note at "
                         "its onset or within a beat of it, and the last note carries the last skeleton note"
                         + (f"; no note near {where}" if where else "; chords compete for the same notes"))
        for j in range(i):
            # Only identical stress patterns force an identical rhythm: on a repeated melody with different
            # stresses the rhythm adapts to the words (en_S1 stalled when both were required).
            if p["lines"][j]["group"] == pl["group"] and lines[j].pattern == L.pattern \
                    and parse_rhythm(R[j]["rhythm"]) != parse_rhythm(R[i]["rhythm"]):
                v.append(f"lines {j + 1} and {i + 1} share melody {pl['group']} and the same stress pattern: "
                         "same rhythm")
    # the push cap is per song (builder-check ruling): lines are free, the song keeps pushes a minority
    if not v and st.syncopation.push_offsets and n_stressed \
            and len(pushes) / n_stressed > st.syncopation.max_push_share + 1e-9:
        where: dict[int, list[str]] = {}
        for li, tok in pushes:
            where.setdefault(li, []).append(tok)
        v.append(f"{len(pushes)} of {n_stressed} stressed syllables are pushed ({100 * len(pushes) / n_stressed:.0f} %); "
                 f"the {st.name} style allows at most {100 * st.syncopation.max_push_share:.0f} %. Pushed: "
                 + "; ".join(f"line {li + 1} ({', '.join(t)})" for li, t in sorted(where.items()))
                 + ". Put some of them on the beat")
    return v


UNPREPARED = ("unprepared",)   # common practice: every other non-chord type (harmony.nonchord_type) is allowed


def surface_notes(lines: list[Line], a: dict):
    """Per line: [(onset eighths in line, dur, pitch or None for a rest, kind, syllable index)]."""
    out = []
    for i, (row, sl) in enumerate(zip(rhythm_slots(lines, a), a["surface"]["lines"])):
        pitches = [midi(x) for x in sl["pitches"].replace("|", " ").split()]
        k, line = 0, []
        for t, d, kind, si in row:
            if kind == "~":
                line.append((t, d, None, kind, None))
            else:
                line.append((t, d, pitches[k] if k < len(pitches) else None, kind, si))
                k += 1
        out.append((line, len(pitches)))
    return out


def validate_surface(lines: list[Line], a: dict) -> list[str]:
    p, h, v = a["plan"], a["harmony"], []
    st = style_of(a)
    bar = bar_8ths(p["meter"])
    S = a["surface"].get("lines", [])
    if len(S) != len(lines):
        return [f"surface has {len(S)} lines, the lyrics have {len(lines)}"]
    try:
        notes = surface_notes(lines, a)
    except ValueError as e:
        return [str(e)]
    progs = [line_progression(a, j) for j in range(len(h["lines"]))]
    for i, ((line, n_given), hl, sk) in enumerate(zip(notes, h["lines"], a["skeleton"]["lines"])):
        slots = [x for x in line if x[3] != "~"]
        if n_given != len(slots):
            v.append(f"line {i + 1}: {n_given} pitches for {len(slots)} note slots (syllables and melismas)")
            continue
        # chord and skeleton note at each chord onset
        chord_times, t = [], 0.0   # (onset in the line, index of the chord in the line's readings)
        for b in bars_of(hl["chords"]):
            for k, sym in enumerate(b):
                chord_times.append((t + k * bar / len(b), len(chord_times)))
            t += bar
        skel = [midi(x) for b in bars_of(sk["notes"]) for x in b]

        def sounding(time):
            hit = [x for x in line if x[0] <= time + 1e-6 < x[0] + x[1]]
            return hit[0][2] if hit else None

        def chord_at(time):
            return [c for ct, c in chord_times if ct <= time + 1e-6][-1]
        missing = [k for k, ((ct, _), sn) in enumerate(zip(chord_times, skel))
                   if sounding(ct) != sn
                   and not any(x[2] == sn and abs(x[0] - ct) <= beat_8ths(p["meter"], p.get("meter_groups")) + 1e-6 for x in slots)]
        if missing and missing[-1] == len(skel) - 1:
            v.append(f"line {i + 1}: the last chord's skeleton note is not sung at or within a beat of it")
        elif len(missing) > 0.25 * len(skel):
            v.append(f"line {i + 1}: the melody leaves its skeleton (skeleton notes {[k + 1 for k in missing]} are "
                     "not sung at or within a beat of their chord)")
        if slots[-1][2] != skel[-1]:
            v.append(f"line {i + 1}: the line must end on its skeleton's last note")
        # a pushed stressed syllable is judged against the chord at its felt position, the next chord (builder-
        # check ruling); across the line end that is the next line's first chord
        line_len = sum(x[1] for x in line) - pickup_length(a["rhythm"]["lines"][i]["rhythm"])   # from the barline
        syl_on = [x[0] for x in slots if x[3] == "n"]
        nxt_line = next((x[0] for x in notes[i + 1][0] if x[3] == "n"), None) if i + 1 < len(notes) else None
        fpos = []
        for k, x in enumerate(slots):
            if x[3] == "n" and lines[i].stressed[x[4]]:
                later = [o for o in syl_on if o > x[0] + 1e-9]
                after = later[0] if later else (line_len if i + 1 == len(notes) else  # the song's end
                                                None if nxt_line is None else line_len + nxt_line)
                f = felt_8ths(x[0], after, p["meter"], st, p.get("meter_groups"))
                # the felt chord only when this note itself (with any rest after it) reaches the felt beat: a
                # melisma note that takes the beat leaves the first note under its onset chord (review, Medium)
                nxt_note = slots[k + 1][0] if k + 1 < len(slots) else None
                fpos.append(f if nxt_note is None or nxt_note > f + 1e-9 else x[0])
            else:
                fpos.append(x[0])

        def chord_for(k) -> tuple[int, int]:
            """(line, chord index) of the chord a note is judged against: across the line end, the next line's
            first chord."""
            if fpos[k] < -1e-6:   # a pickup: under the previous line's last chord (the first chord before line 1)
                return (i - 1, len(progs[i - 1].readings) - 1) if i else (i, 0)
            if fpos[k] >= line_len - 1e-6 and i + 1 < len(h["lines"]):
                return i + 1, 0
            return i, chord_at(fpos[k])

        if st.hold_mode:
            for k, x in enumerate(slots):
                key_i = progs[i].key
                if plan_metre(p).weight(fpos[k] / 2) >= 0.5 and x[2] % 12 not in key_i.pcs:
                    d, alt = key_i.degree(x[2])
                    v.append(f"line {i + 1}, note {k + 1}: {key_i.spell(x[2])} (degree {d}{'b' if alt < 0 else '#' if alt > 0 else ''}) "
                             f"is outside {key_i.name} on a strong position; in the {st.name} style the declared "
                             "mode is held (chromatic passing notes belong on weak positions)")
        for k, x in enumerate(slots):
            li, ci = chord_for(k)
            # a chord tone, an extension the style sings as one, or a blue note over a T or D reading (colour)
            if note_role(x[2], progs[li].readings[ci], progs[li].key, st) in ("chord_tone", "extension", "blue"):
                continue
            prev = slots[k - 1][2] if k else None
            nxt = slots[k + 1][2] if k + 1 < len(slots) else None
            # a repeated tone was prepared by the note before it (judged there), as before
            kind = nonchord_type(prev, x[2], nxt, False)
            if prev != x[2] and kind in UNPREPARED:
                # the message names the non-chord type (brief, Task 13), then today's instruction
                v.append(f"line {i + 1}, note {k + 1}: an {kind} non-chord tone (leapt into and out of); "
                         f"a note outside the chord must be reached or left by step")
            elif prev != x[2] and kind not in st.voice_leading.nonchord_types:
                v.append(f"line {i + 1}, note {k + 1}: a {kind} non-chord tone is not among the {st.name} style's "
                         f"non-chord types ({', '.join(sorted(st.voice_leading.nonchord_types))})")
            if plan_metre(p).weight(fpos[k] / 2) == 1.0 and x[1] >= bar / 2 \
                    and (nxt is None or abs(nxt - x[2]) > 2):
                v.append(f"line {i + 1}, note {k + 1}: a long dissonance on the downbeat that does not resolve by step")
        if st.voice_leading.parallels == "forbid":
            for k in parallel_chords(progs[i].readings, chord_times, sounding):
                v.append(f"line {i + 1}: parallel fifths/octaves between melody and bass at chord {k + 1}")
        for k, x in enumerate(slots[:-1]):  # tendency tones resolve (handbook, *How chords resolve*)
            nxt = slots[k + 1][2]
            if nxt == x[2]:
                continue  # a held or repeated tendency tone resolves later
            li, ci = chord_for(k)
            r, change = progs[li].readings[ci], chord_for(k + 1) != (li, ci)
            for tend in progs[li].tendencies(ci):
                if x[2] % 12 != tend.pc:
                    continue
                step = nxt - x[2]
                if tend.reason.startswith("the seventh of"):   # on every note under the chord, as before
                    if not -2 <= step < 0:
                        v.append(f"line {i + 1}, note {k + 1}: the seventh of {r.symbol} in the melody must fall "
                                 "by step")
                elif not change:
                    continue   # the other tendencies resolve where the chord changes
                elif tend.reason.startswith("the leading tone"):
                    if not (step == 1 or -2 <= step < 0):
                        v.append(f"line {i + 1}, note {k + 1}: the leading tone must rise to the tonic "
                                 "(or step down in a falling line), not leap away")
                elif not 0 < step * tend.direction <= 2:
                    v.append(f"line {i + 1}, note {k + 1}: {tend.reason} (by step)")
        ints = [b[2] - a_[2] for a_, b in zip(slots, slots[1:])]
        for k in range(len(ints) - 1):
            if abs(ints[k]) >= st.gap_fill_from and not (ints[k] * ints[k + 1] < 0 and abs(ints[k + 1]) <= 4):
                v.append(f"line {i + 1}: the leap of {abs(ints[k])} semitones at note {k + 2} is not followed by a "
                         "step back (gap fill)")
        if any(abs(x) > st.max_leap for x in ints):
            v.append(f"line {i + 1}: a leap larger than {st.max_leap} semitones")
        for j in range(i):
            if p["lines"][j]["group"] == p["lines"][i]["group"] \
                    and parse_rhythm(a["rhythm"]["lines"][j]["rhythm"]) == parse_rhythm(a["rhythm"]["lines"][i]["rhythm"]) \
                    and [midi(x) for x in S[j]["pitches"].replace("|", " ").split()] \
                    != [midi(x) for x in S[i]["pitches"].replace("|", " ").split()]:
                v.append(f"lines {j + 1} and {i + 1} share melody {p['lines'][i]['group']}: same pitches")
    lo_hi = [x[2] for line, _ in notes for x in line if x[2] is not None]
    if lo_hi and max(lo_hi) - min(lo_hi) > st.max_range:
        v.append(f"the melody spans {max(lo_hi) - min(lo_hi)} semitones; keep it within {st.max_range}")
    if not v:
        peaks = [max(x[2] for x in line if x[2] is not None) for line, _ in notes]
        c = climax(p)
        same = [k for k in range(len(peaks)) if base(p["lines"][k]["group"]) == base(p["lines"][c]["group"])]
        if max(peaks[k] for k in same) < max(peaks):
            v.append(f"the highest note is in line {peaks.index(max(peaks)) + 1}; the plan puts the climax in "
                     f"line {c + 1}")
    return v


def parallel_chords(readings, chord_times, sounding) -> list[int]:
    """Chord indices (0-based) reached in parallel fifths or octaves: the melody note sounding at each chord change
    against the chord's bass (in the octave below middle C), as score_spec.outer_parallels measures it."""
    pairs = [(sounding(ct), 48 + name_pc(readings[c].bass), c) for ct, c in chord_times]
    out = []
    for a_, b in zip(pairs, pairs[1:]):
        if a_[0] is None or b[0] is None:
            continue
        if any(m.kind in ("parallel5", "parallel8") for m in outer_voice_motion([a_[0], b[0]], [a_[1], b[1]])):
            out.append(b[2])
    return out


VALIDATORS = {"plan": validate_plan, "harmony": validate_harmony, "skeleton": validate_skeleton,
              "rhythm": validate_rhythm, "surface": validate_surface}
STAGES = list(VALIDATORS)


def assemble(lines: list[Line], a: dict, lyrics_rel: str, title: str = "") -> str:
    """The lead sheet (compose.py format) from the five artifacts."""
    p = a["plan"]
    out = [f"# Staged draft {title}: plan -> harmony -> skeleton -> rhythm -> surface (scripts/music_spec/staged.py)",
           f"meter: {p['meter']}", *([f"groups: {p['meter_groups']}"] if p.get("meter_groups") else []),
           f"key: {p['key']}", f"bpm: {p['bpm']}", f"lyrics: {lyrics_rel}",
           f"style: {style_of(a).name}"]  # compose.py copies it into the sidecar; Spec.style reads it there
    notes = [list(row) for row, _ in surface_notes(lines, a)]
    pk = [pickup_length(r["rhythm"]) for r in a["rhythm"]["lines"]]
    for i in range(1, len(notes)):   # a pickup sings in the previous line's closing rest
        need = pk[i]
        while need > 1e-9 and notes[i - 1] and notes[i - 1][-1][3] == "~":
            t, d, pitch, kind, si = notes[i - 1].pop()
            if d > need + 1e-9:
                notes[i - 1].append((t, d - need, pitch, kind, si))
            need -= min(d, need)
    bar = bar_8ths(p["meter"])
    if pk and pk[0]:   # the first line's pickup: an intro bar of rests ending in it
        lead_in = (-pk[0]) % bar
        notes[0] = ([(-bar, lead_in, None, "~", None)] if lead_in else []) + notes[0]
    section = None
    for i, L in enumerate(lines):
        if L.section != section:
            section = L.section
            idx = [i]  # this block only: a repeated section (the second chorus) gets its own chords line
            while idx[-1] + 1 < len(lines) and lines[idx[-1] + 1].section == section:
                idx.append(idx[-1] + 1)
            out.append(f"% {section}")
            if p["lines"][i].get("key") is not None:   # a section key: compose.py reads it as a key change
                out.append(f"key: {p['lines'][i]['key']}")
            out.append("chords: " + ("- | " if i == 0 and pk and pk[0] else "")   # no chord over the intro bar
                       + " | ".join(a["harmony"]["lines"][j]["chords"] for j in idx))
        toks = []
        key = line_key(a, i)
        for t, d, pitch, kind, si in notes[i]:
            name = None if pitch is None else key.spell(pitch)
            toks.append(f"~:{dur_text(d)}" if kind == "~" else f"_:{name}:{dur_text(d)}" if kind == "_" else
                        f"{L.tokens[si]}:{name}:{dur_text(d)}")
        out.append(" ".join(toks))
    return "\n".join(out) + "\n"

