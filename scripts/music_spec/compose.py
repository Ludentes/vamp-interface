"""Format a hand-written lead sheet into native YuE2 ABC plus a lyric sidecar.

Every musical decision is in the source file; this only does notation bookkeeping (bar splits,
ties, accidental spelling, chord placement inside held notes). Source format (*.lead):

    meter: 4/4
    key: Eb            # ABC key: Eb, Cm, F#m ...
    bpm: 66
    lyrics: data/song_spec/lyrics/umka.ru.txt
    style: common_practice   # optional: a styles.py profile, copied into the sidecar (absent = common practice)
    % intro                                # an instrumental section: chords and rests only
    chords: Eb | Bb7
    ~:16
    % verse
    chords: Eb | Cm Ab | Bb7 | Eb          # one entry per bar; "Cm Ab" splits the bar in halves
    втём:G4:3 ных:F4:1 ~:2 за:Eb4:2 ...    # syllable:pitch:eighths ; "_" melisma ; "~:2" rest
    ...                                    # one lyric line per text line
    repeat: chorus                         # song form: an earlier section again (barline to barline);
                                           # the lyric file must write the repeated lines out again

Usage: python -m scripts.music_spec.compose DRAFT.lead  -> DRAFT.abc + DRAFT.lyrics.json
"""
from __future__ import annotations

import json
import re
import sys
from fractions import Fraction
from pathlib import Path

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
        m = re.fullmatch(r"(meter|key|bpm|lyrics|title|style):\s*(.+)", line)
        if m:
            head[m.group(1)] = m.group(2).strip()
            continue
        if line.startswith("chords:"):
            chords += [c.strip() for c in line[7:].split("|")]
            continue
        sung = False
        for tok in line.split():
            syl, pitch, dur = tok.rsplit(":", 2) if tok.count(":") >= 2 else (tok.split(":")[0], None, tok.split(":")[1])
            units = Fraction(dur) * 4
            if units.denominator != 1 or units <= 0:
                raise ValueError(f"{tok!r}: durations must be whole 32nds (eighths in steps of 0.25)")
            units = int(units)
            if syl == "~" or pitch is None:
                events.append((units, None, None, None))
            else:
                events.append((units, abc_pitch(pitch), syl, line_i))
                sung = True
        if sung:
            line_i += 1
    return head, sections, events, chords


def build(text: str) -> tuple[str, dict]:
    head, sections, events, chords = parse_lead(text)
    n, d = map(int, head["meter"].split("/"))
    bar_units = 32 * n // d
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
    out = ["X:1", "T:", f"M:{n}/{d}", "L:1/32", f"Q:1/4={head['bpm']}",
           'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
           'V: Ins clef=treble name="Ins Melody" snm="Inst."', f"K:{head['key']}"]
    b = 0
    while b < nbars:
        if b in sec_bar:
            out.append(f"% {sec_bar[b]}")
        group = [b]
        while len(group) < 4 and group[-1] + 1 < nbars and group[-1] + 1 not in sec_bar:
            group.append(group[-1] + 1)
        out += ["V: Vocal", "|".join("".join(bars[x]) for x in group) + "|",
                "V: Ins", f"Z{len(group) if len(group) > 1 else ''}|"]
        b = group[-1] + 1
    side = {"lyrics": head["lyrics"], "written_by": "Claude (author draft, scripts/music_spec/compose.py format)",
            "lines": [" ".join(tokens[i]) for i in sorted(tokens)]}
    if "style" in head:  # the style travels with the draft (the ABC is unchanged)
        get_style(head["style"])  # an unknown style fails here, with the known names
        side["style"] = head["style"]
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
