"""Variants of a lead sheet that differ in one musical decision.

A variant is the same draft with one field changed; `check_same_except` refuses anything else. Harmony is read by
`scripts.music_spec.harmony` (through `Spec.progressions`), never by a table here.
"""
from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from scripts.music_spec.compose import build, parse_lead
from scripts.music_spec.harmony import name_pc, parse_key
from scripts.music_spec.spec import Spec, load_draft


class VariantError(ValueError):
    pass


@dataclass(frozen=True)
class Arrival:
    line: int         # 1-based line of the lead text holding the `before` chord
    chord_index: int  # 0-based position of that chord among the symbols on its line ("-" counted)
    before: str       # the dominant-function chord
    home: str         # the tonic chord it goes to
    key: str          # the key in force at the home chord


def lead_spec(text: str, name: str = "draft") -> Spec:
    """The lead compiled and loaded the way a build loads it (sidecar keys, full chord symbols, lyrics)."""
    abc, side = build(text)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / f"{name}.abc"
        path.write_text(abc, encoding="utf-8")
        path.with_suffix(".lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
        return load_draft(path)


def _chord_sources(text: str) -> list[tuple[int, int, int, int]]:
    """One (line index, symbol index on the line, start column, end column) per chord of the compiled song, in song
    order; a `repeat:` section points back at the lines it repeats (compose.parse_lead expands it the same way)."""
    bars: list[list[tuple[int, int, int, int, str]]] = []
    marks: list[tuple[str, int]] = []   # (section name, first bar)
    for li, raw in enumerate(text.splitlines()):
        stripped = raw.strip()
        if stripped.startswith("% "):
            marks.append((stripped[2:].strip(), len(bars)))
            continue
        code = re.split(r"(?:^|\s)#", raw, maxsplit=1)[0]
        if code.strip().startswith("repeat:"):
            name = code.strip()[7:].strip()
            i = next(k for k, (n, _) in enumerate(marks) if n == name)
            stop = marks[i + 1][1] if i + 1 < len(marks) else len(bars)
            again = bars[marks[i][1]:stop]
            marks.append((f"{name} (repeat)", len(bars)))
            bars += again
        elif code.strip().startswith("chords:"):
            col, index = code.index("chords:") + 7, 0
            for part in code[col:].split("|"):
                bar = []
                for m in re.finditer(r"\S+", part):
                    bar.append((li, index, col + m.start(), col + m.end(), m.group()))
                    index += 1
                bars.append(bar)
                col += len(part) + 1
    spec_bars = len(lead_spec(text).bars)
    return [s[:4] for bar in bars[:spec_bars] for s in bar if s[4] != "-"]


def _readings(spec: Spec) -> list:
    return [r for _, prog in spec.progressions() for r in prog.readings]


def _find(text: str) -> list[tuple[Arrival, int, int, int, str]]:
    """(arrival, line index, start column, end column, home symbol), one per source chord."""
    spec, sources = lead_spec(text), _chord_sources(text)
    if len(sources) != len(spec.chords):
        raise VariantError(f"cannot locate the chords in the lead: {len(sources)} written, {len(spec.chords)} read")
    readings, found, seen = _readings(spec), [], set()
    for i, (before, home) in enumerate(zip(readings, readings[1:])):
        if not (before.function == "D" and home.function == "T" and home.degree == 1 and home.alteration == 0):
            continue
        li, index, start, end = sources[i]
        if (li, index) in seen:
            continue
        seen.add((li, index))
        key = spec.key_at(spec.chords[i + 1].time).name
        found.append((Arrival(li + 1, index, before.symbol, home.symbol, key), li, start, end, home.symbol))
    return found


def arrivals(lead_text: str) -> list[Arrival]:
    """Each place where a dominant-function chord is followed by the local tonic. A repeated section is one place
    in the source."""
    return [f[0] for f in _find(lead_text)]


def _fourth(home: str, key_name: str) -> str:
    """The subdominant chord with the home chord's colour: maj7 stays maj7, a minor key's m7 stays m7."""
    key = parse_key(key_name)
    root = re.sub(r"-?\d+$", "", key.spell(60 + (name_pc(key.tonic) + 5) % 12))
    quality = re.fullmatch(r"[A-G](?:bb|##|b|#)?(.*?)(?:/.*)?", home).group(1)
    return root + quality


def with_dominant(lead_text: str, to: Literal["IV", "I"]) -> str:
    """The lead with the chord before each arrival home replaced by IV or by the home chord itself."""
    if to not in ("IV", "I"):
        raise VariantError(f"dominant can become IV or I, not {to!r}")
    found = _find(lead_text)
    if not found:
        raise VariantError("no dominant before home in this draft: there is nothing to change")
    lines = lead_text.splitlines(keepends=True)
    # right to left, so earlier columns on a line stay valid
    for arrival, li, start, end, home in sorted(found, key=lambda f: (f[1], f[2]), reverse=True):
        new = home if to == "I" else _fourth(home, arrival.key)
        lines[li] = lines[li][:start] + new + lines[li][end:]
    out = "".join(lines)
    check_same_except(lead_text, out, "chords")
    return out


def _first_difference(what: str, a: list, b: list) -> None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            raise VariantError(f"{what} {i + 1} differs: {x!r} became {y!r}")
    if len(a) != len(b):
        raise VariantError(f"{what} count differs: {len(a)} became {len(b)}")


def check_same_except(a: str, b: str, field: Literal["chords", "rhythm"]) -> None:
    """Raise VariantError naming the first difference between two leads outside `field`. "rhythm" allows only the
    onsets and lengths of notes and rests; "chords" allows only the chord lines."""
    if field not in ("chords", "rhythm"):
        raise VariantError(f"unknown field {field!r}")
    head_a, sec_a, ev_a, chords_a, keys_a = parse_lead(a)
    head_b, sec_b, ev_b, chords_b, keys_b = parse_lead(b)
    _first_difference("header", sorted(head_a.items()), sorted(head_b.items()))
    total_a, total_b = sum(e[0] for e in ev_a), sum(e[0] for e in ev_b)
    if total_a != total_b:   # first: a longer note also moves every later section and key change
        raise VariantError(f"song length differs: {float(total_a) / 8:g} quarters became {float(total_b) / 8:g}")
    _first_difference("key change", keys_a, keys_b)
    _first_difference("section", sec_a, sec_b)
    if field == "chords":
        _first_difference("note or rest (length, pitch, syllable, line)", ev_a, ev_b)
        return
    _first_difference("chord bar", [c.split() for c in chords_a], [c.split() for c in chords_b])
    sung_a, sung_b = [e for e in ev_a if e[1] is not None], [e for e in ev_b if e[1] is not None]
    for i, ((_, pa, sa, la), (_, pb, sb, lb)) in enumerate(zip(sung_a, sung_b)):
        for what, x, y in (("pitch", pa, pb), ("syllable", sa, sb), ("lyric line", la, lb)):
            if x != y:
                raise VariantError(f"{what} of note {i + 1} differs: {x!r} became {y!r}")
    if len(sung_a) != len(sung_b):
        raise VariantError(f"syllable count differs: {len(sung_a)} became {len(sung_b)}")
