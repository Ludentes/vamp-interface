"""Format a hand-written lead sheet into native YuE2 ABC plus a lyric sidecar.

Every musical decision is in the source file; this only does notation bookkeeping (bar splits,
ties, accidental spelling, chord placement inside held notes). Source format (*.lead):

    meter: 4/4
    groups: 3+2        # optional beat grouping (meter.GROUPINGS: 5/4 3+2 or 2+3, 7/8, 7/4, 9/8), into the sidecar
    key: Eb            # declared key: Eb, Cm, F#m, F dorian, D mixolydian (harmony.parse_key)
    bpm: 66
    lyrics: data/song_spec/lyrics/umka.ru.txt
    style: common_practice   # optional: a styles.py profile, copied into the sidecar (absent = common practice)
    riff: 1 b3 4 5 | b7 5 4 b3   # optional: a one- or two-bar riff/ostinato in chord-relative degrees, one per
                                 # eighth ("-" a rest), into the sidecar (absent = the style's default_riff)
    % intro                                # an instrumental section: chords and rests only
    chords: Eb | Bb7
    ~:16
    % verse
    chords: Eb | Cm Ab | Bb7 | Eb          # one entry per bar; "Cm Ab" splits the bar in halves
    втём:G4:3 ных:F4:1 ~:2 за:Eb4:2 ...    # syllable:pitch:eighths ; "_" melisma ; "~:2" rest ; 2/3 a
                                           # triplet eighth: the ABC gets the nearest 32nds, the sidecar
                                           # "timing" the exact onsets and lengths (quarters)
    ...                                    # one lyric line per text line
    repeat: chorus                         # song form: an earlier section again (barline to barline);
                                           # the lyric file must write the repeated lines out again
    % bridge
    key: Ab                                # a key change: after a "% section" line (direct modulation), or
                                           # between lyric lines after a pivot chord; at a barline
    ... [K:G] ...                          # inline in a note line: a key change there (G0 rejects one inside a
                                           # lyric line; written so drafts can be checked)

The ABC gets `K:` with the declared key's signature (F dorian -> K:Cm, harmony.KeySpec.abc_key); the sidecar gets
`"keys": [[time_q, "F dorian"], ...]` whenever a key is modal or changes.

Usage: python -m scripts.music_spec.compose DRAFT.lead  -> DRAFT.abc + DRAFT.lyrics.json
"""
from __future__ import annotations

import json
import re
import sys
from fractions import Fraction
from pathlib import Path

from .harmony import parse_key
from .meter import Metre
from .spec import native_symbol
from .styles import get_style

ALLOWED = (48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1)
LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def split_units(u: int) -> list[int]:
    out = []
    while u:
        d = next(x for x in ALLOWED if x <= u)
        out.append(d)
        u -= d
    return out


def abc_pitch(name: str) -> str:
    m = re.fullmatch(r"([A-G])(bb|##|b|#|n)?(\d)", name)
    if not m:
        raise ValueError(f"bad pitch {name!r}")
    letter, acc, octave = m.group(1), m.group(2) or "n", int(m.group(3))
    prefix = {"n": "=", "b": "_", "bb": "__", "#": "^", "##": "^^"}[acc]
    if octave >= 5:
        return prefix + letter.lower() + "'" * (octave - 5)
    return prefix + letter + "," * (4 - octave)


def parse_lead(text: str):
    head, sections, events = {}, [], []  # events: (units, abc pitch or None, token or None, line)
    keys: list[tuple[int, str]] = []     # key changes after the start: (units, declared key text)
    chords: list[str] = []
    marks: list[tuple[str, int, int]] = []  # (section name, first event, first chord bar)
    line_i = 0
    for raw in text.splitlines():
        # '#' starts a comment only at line start or after whitespace: F#4 and key: F#m are notes
        line = re.split(r"(?:^|\s)#", raw, maxsplit=1)[0].strip() if not raw.strip().startswith("% ") else raw.strip()
        if not line:
            continue
        if line.startswith("% "):
            sections.append((sum(e[0] for e in events), line[2:].strip()))
            marks.append((line[2:].strip(), len(events), len(chords)))
            continue
        if line.startswith("repeat:"):  # song form: play an earlier section again, e.g. "repeat: chorus"
            name = line[7:].strip()
            n, d = map(int, head["meter"].split("/"))
            bar_units = 32 * n // d
            i = next((k for k, mk in enumerate(marks) if mk[0] == name), None)
            if i is None:
                raise ValueError(f"repeat: {name}: no earlier section of that name ({[m[0] for m in marks]})")
            e0, c0 = marks[i][1], marks[i][2]
            e1, c1 = (marks[i + 1][1], marks[i + 1][2]) if i + 1 < len(marks) else (len(events), len(chords))
            start, stop = sum(e[0] for e in events[:e0]), sum(e[0] for e in events[:e1])
            if start % bar_units or stop % bar_units or sum(e[0] for e in events) % bar_units:
                raise ValueError(f"repeat: {name}: the section and the music before the repeat must end on a barline")
            if (stop - start) // bar_units != c1 - c0:
                raise ValueError(f"repeat: {name}: {(stop - start) // bar_units} bars but {c1 - c0} chord bars")
            sections.append((sum(e[0] for e in events), name))
            marks.append((f"{name} (repeat)", len(events), len(chords)))
            lines_used = sorted({e[3] for e in events[e0:e1] if e[3] is not None})
            remap = {old: line_i + k for k, old in enumerate(lines_used)}
            events += [(u, p, t, remap.get(li) if li is not None else None) for u, p, t, li in events[e0:e1]]
            chords += chords[c0:c1]
            line_i += len(lines_used)
            continue
        m = re.fullmatch(r"(meter|groups|key|bpm|lyrics|title|style|riff):\s*(.+)", line)
        if m:
            if m.group(1) == "key" and events:   # a key change (after the first note or rest)
                keys.append((sum(e[0] for e in events), m.group(2).strip()))
            else:
                head[m.group(1)] = m.group(2).strip()
            continue
        if line.startswith("chords:"):
            chords += [c.strip() for c in line[7:].split("|")]
            continue
        sung = False
        for tok in line.split():
            inline = re.fullmatch(r"\[K:([^\]]+)\]", tok)
            if inline:   # a key change inside a note line
                keys.append((sum(e[0] for e in events), inline.group(1).strip()))
                continue
            syl, pitch, dur = tok.rsplit(":", 2) if tok.count(":") >= 2 else (tok.split(":")[0], None, tok.split(":")[1])
            units = Fraction(dur) * 4
            if units.denominator not in (1, 3) or units <= 0:
                raise ValueError(f"{tok!r}: durations must be whole 32nds (eighths in steps of 0.25) or triplets "
                                 "(2/3, 4/3, 1/3 of an eighth)")
            units = int(units) if units.denominator == 1 else units
            if syl == "~" or pitch is None:
                events.append((units, None, None, None))
            else:
                events.append((units, abc_pitch(pitch), syl, line_i))
                sung = True
        if sung:
            line_i += 1
    return head, sections, events, chords, keys


def round_tuplets(events):
    """Triplet durations (units with denominator 3) onto the ABC's 32nd grid: each event's start and end rounded,
    so every position that was on the grid (beats, barlines) stays and each beat's sum stays exact. -> (events in
    whole 32nds, sidecar timing [[onset_q, dur_q] as fraction strings] of the vocal notes, or None without
    triplets)."""
    if all(isinstance(e[0], int) for e in events):
        return events, None
    out, timing, pos = [], [], Fraction(0)
    for units, pitch, syl, line in events:
        a, b = round(pos), round(pos + units)
        if b <= a:
            raise ValueError(f"a triplet of {units / 4} eighths is too short for the ABC's 32nd grid")
        out.append((b - a, pitch, syl, line))
        if pitch is not None:
            timing.append([str(pos / 8), str(Fraction(units) / 8)])
        pos += units
    return out, timing


def build(text: str) -> tuple[str, dict]:
    head, sections, events, chords, key_changes = parse_lead(text)
    n, d = map(int, head["meter"].split("/"))
    if "groups" in head:   # beat grouping: the ABC writes the plain M:, the sidecar the grouping
        Metre(f"{n}/{d}", head["groups"])   # an unaccepted grouping fails here, naming the accepted forms
    bar_units = 32 * n // d
    events, timing = round_tuplets(events)
    total = sum(e[0] for e in events)
    if total % bar_units:
        events.append((bar_units - total % bar_units, None, None, None))
        total = sum(e[0] for e in events)
    nbars = total // bar_units
    if len(chords) < nbars:
        raise ValueError(f"{nbars} bars but {len(chords)} chord entries")
    chord_at: dict[int, str] = {}
    for b, entry in enumerate(chords[:nbars]):
        parts = entry.split()
        if bar_units % len(parts):
            raise ValueError(f"bar {b + 1}: {len(parts)} chords do not split the bar evenly")
        for k, sym in enumerate(parts):
            if sym != "-":
                chord_at[b * bar_units + k * bar_units // len(parts)] = sym
    cuts = sorted(set(range(0, total + 1, bar_units)) | set(chord_at))
    # split events at barlines and chord onsets
    bars: list[list[str]] = [[] for _ in range(nbars)]
    tokens: dict[int, list[str]] = {}
    t = 0
    for units, pitch, syl, line in events:
        start, end = t, t + units
        pieces = [c for c in cuts if start < c < end]
        bounds = [start] + pieces + [end]
        if syl is not None:
            tokens.setdefault(line, []).append(syl)
        for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
            bar = a // bar_units
            units_here = split_units(b - a)
            for j, u in enumerate(units_here):
                sym = f'"{native_symbol(chord_at[a])}"' if j == 0 and a in chord_at else ""
                if pitch is None:
                    bars[bar].append(f"{sym}z{u}")
                else:
                    last = i == len(bounds) - 2 and j == len(units_here) - 1
                    bars[bar].append(f"{sym}{pitch}{u}{'' if last else '-'}")
        t = end
    sec_bar = {s // bar_units: name for s, name in sections}
    keys = [(0, parse_key(head["key"]))]
    for units, text_key in key_changes:
        if units % bar_units:
            raise ValueError(f"key: {text_key} at {units / 8:g} quarters: a key change goes at a barline")
        keys = [k for k in keys if k[0] != units] + [(units, parse_key(text_key))]
    key_bar = {u // bar_units: k for u, k in keys[1:]}
    out = ["X:1", "T:", f"M:{n}/{d}", "L:1/32", f"Q:1/4={head['bpm']}",
           'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
           'V: Ins clef=treble name="Ins Melody" snm="Inst."', f"K:{keys[0][1].abc_key()}"]
    abc_key = keys[0][1].abc_key()
    b = 0
    while b < nbars:
        if b in sec_bar:
            out.append(f"% {sec_bar[b]}")
        group = [b]
        while len(group) < 4 and group[-1] + 1 < nbars and group[-1] + 1 not in sec_bar \
                and group[-1] + 1 not in key_bar:
            group.append(group[-1] + 1)
        field = []
        if b in key_bar and key_bar[b].abc_key() != abc_key:   # the ABC carries the signature; the sidecar the mode
            abc_key = key_bar[b].abc_key()
            field = [f"K:{abc_key}"]
        out += ["V: Vocal", *field, "|".join("".join(bars[x]) for x in group) + "|",
                "V: Ins", *field, f"Z{len(group) if len(group) > 1 else ''}|"]
        b = group[-1] + 1
    side = {"lyrics": head["lyrics"], "written_by": "Claude (author draft, scripts/music_spec/compose.py format)",
            "lines": [" ".join(tokens[i]) for i in sorted(tokens)]}
    if "style" in head:  # the style travels with the draft (the ABC is unchanged)
        get_style(head["style"])  # an unknown style fails here, with the known names
        side["style"] = head["style"]
    if "riff" in head:   # the composer's figure; a figure that does not parse fails here, saying why
        from scripts.music_symbolic.patterns import parse_riff
        parse_riff(head["riff"])
        side["riff"] = head["riff"]
    if "groups" in head:
        side["meter_groups"] = [[0.0, head["groups"]]]
    if timing:   # triplets: the exact onset and duration of every vocal note, in quarters
        side["timing"] = timing
    if len(keys) > 1 or any(k.mode not in ("major", "minor") for _, k in keys):  # a mode or a key change
        side["keys"] = [[u / 8, str(k)] for u, k in keys]
    if any(native_symbol(sym) != sym for sym in chord_at.values()):  # extended chords: keep the full symbols
        side["chords"] = [[a / 8, chord_at[a]] for a in sorted(chord_at)]
    return "\n".join(out) + "\n", side


def main(argv=None) -> int:
    src = Path((argv or sys.argv[1:])[0])
    abc, side = build(src.read_text(encoding="utf-8"))
    src.with_suffix(".abc").write_text(abc, encoding="utf-8")
    src.with_suffix(".lyrics.json").write_text(json.dumps(side, ensure_ascii=False, indent=1), encoding="utf-8")
    print(src.with_suffix(".abc"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
