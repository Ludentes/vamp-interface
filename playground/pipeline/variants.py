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


def arrival_pairs(spec: Spec) -> list[tuple[int, int]]:
    """(dominant, home) indices in `spec.chords`: each dominant-function chord followed by the local tonic. A tonic in
    second inversion is not home yet (it leans on the chord after it), so it is looked past. Across a key change the
    dominant, read in the old key, must also point at the new home's root."""
    readings, out = _readings(spec), []

    def tonic(r) -> bool:
        return r.function == "T" and r.degree == 1 and r.alteration == 0

    for i, before in enumerate(readings[:-1]):
        j = i + 1
        while j < len(readings) and tonic(readings[j]) and readings[j].inversion == 2:
            j += 1
        if before.function != "D" or j == len(readings) or not tonic(readings[j]):
            continue
        home = readings[j]
        if spec.key_at(spec.chords[i].time) != spec.key_at(spec.chords[j].time):
            step = (name_pc(before.root) - name_pc(home.root)) % 12   # V, subV, vii
            if not (step == 7 or (step == 1 and before.quality == "dom")
                    or (step == 11 and before.quality.startswith("dim"))):
                continue
        out.append((i, j))
    return out


def arrival_indices(spec: Spec) -> list[int]:
    """The indices of the dominants of `arrival_pairs`."""
    return [i for i, _ in arrival_pairs(spec)]


def run_start(readings: list, i: int) -> int:
    """The first chord of the unbroken run of the dominant at `i` (`G7 | G7sus4 | G7` is one dominant)."""
    while i > 0 and readings[i - 1].function == "D" and name_pc(readings[i - 1].root) == name_pc(readings[i].root):
        i -= 1
    return i


def _passes(sources: list, values: dict[int, object]) -> None:
    """Refuse when one written chord is read differently in different passes of a repeated section."""
    by_source: dict = {}
    for i, src in enumerate(sources):
        by_source.setdefault(src[:2], set()).add(values.get(i))
    for (li, _), seen in by_source.items():
        if len(seen) > 1:
            raise VariantError(f"the passes of the repeat disagree about the chord on line {li + 1}: "
                               "it leads home in one and not in another")


def _find(text: str):
    """-> (spec, chord sources, readings, {chord index: Arrival} for every pass)."""
    spec, sources = lead_spec(text), _chord_sources(text)
    if len(sources) != len(spec.chords):
        raise VariantError(f"cannot locate the chords in the lead: {len(sources)} written, {len(spec.chords)} read")
    readings = _readings(spec)
    found = {i: Arrival(sources[i][0] + 1, sources[i][1], readings[i].symbol, readings[j].symbol,
                        spec.key_at(spec.chords[j].time).name) for i, j in arrival_pairs(spec)}
    _passes(sources, {i: (a.home, a.key) for i, a in found.items()})
    return spec, sources, readings, found


def arrivals(lead_text: str) -> list[Arrival]:
    """Each place where a dominant-function chord is followed by the local tonic. A repeated section is one place
    in the source."""
    unique = {}
    for arrival in _find(lead_text)[3].values():
        unique.setdefault((arrival.line, arrival.chord_index), arrival)
    return list(unique.values())


def _fourth(home: str, key_name: str) -> str:
    """The subdominant chord with the home chord's colour: m7 in a minor key; maj7 in a major one, also before a
    sixth chord (IV6 and iv6 have the notes of the ii chord). Another colour (triad, blues 7) is kept."""
    key = parse_key(key_name)
    root = re.sub(r"-?\d+$", "", key.spell(60 + (name_pc(key.tonic) + 5) % 12))
    if key.is_minor_third:
        return root + "m7"
    quality = re.fullmatch(r"[A-G](?:bb|##|b|#)?(.*?)(?:/.*)?", home).group(1)
    return root + ("maj7" if quality in ("6", "69", "6/9") else quality)


def with_dominant(lead_text: str, to: Literal["IV", "I"]) -> str:
    """The lead with each dominant that leads home (its whole run) replaced by IV or by the home chord itself."""
    if to not in ("IV", "I"):
        raise VariantError(f"dominant can become IV or I, not {to!r}")
    _, sources, readings, found = _find(lead_text)
    if not found:
        raise VariantError("no dominant before home in this draft: there is nothing to change")
    new = {}
    for i, arrival in found.items():
        chord = arrival.home if to == "I" else _fourth(arrival.home, arrival.key)
        for j in range(run_start(readings, i), i + 1):
            new[j] = chord
    _passes(sources, new)
    lines = lead_text.splitlines(keepends=True)
    edits = {(li, start, end): new[i] for i, (li, _, start, end) in enumerate(sources) if i in new}
    for (li, start, end), chord in sorted(edits.items(), reverse=True):   # right to left: columns stay valid
        lines[li] = lines[li][:start] + chord + lines[li][end:]
    out = "".join(lines)
    check_same_except(lead_text, out, "chords")
    left = arrivals(out)
    if left:
        raise VariantError(f"a dominant still leads home after the change: {left[0].before} before {left[0].home} "
                           f"on line {left[0].line}")
    return out


def with_open_endings(lead_text: str) -> str:
    """The lead with the last note of each sung line that ends on the home note (of the key in force) moved to the next
    note up in the key. Chords, words, rhythm and every other note stay."""
    key, lines, moved = None, lead_text.splitlines(keepends=True), 0
    for li, raw in enumerate(lines):
        declared = re.match(r"\s*key:\s*([^#\n]*(?:#\S[^#\n]*)*)", raw)
        if declared:
            key = parse_key(declared.group(1).strip())
        if raw.lstrip().startswith("%"):
            continue
        if "[K:" in raw:
            raise VariantError(f"line {li + 1} changes key inside the line: its home note is not known")
        code = re.split(r"(?:^|\s)#", raw, maxsplit=1)[0]
        sung = list(re.finditer(r"(?<!\S)[^\s:]+:([A-G](?:bb|##|b|#|n)?)(\d):[\d/.]+(?!\S)", code))
        if not sung or key is None or name_pc(sung[-1].group(1)) != name_pc(key.tonic):
            continue
        last = sung[-1]
        up = min((pc - name_pc(key.tonic)) % 12 for pc in key.names if pc != name_pc(key.tonic) % 12)
        midi = 12 * (int(last.group(2)) + 1) + name_pc(last.group(1)) + up
        lines[li] = raw[:last.start(1)] + key.spell(midi) + raw[last.end(2):]
        moved += 1
    if not moved:
        raise VariantError("no line ends on the home note in this draft: there is nothing to change")
    out = "".join(lines)
    check_same_except(lead_text, out, "endings")
    return out


def _first_difference(what: str, a: list, b: list) -> None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            raise VariantError(f"{what} {i + 1} differs: {x!r} became {y!r}")
    if len(a) != len(b):
        raise VariantError(f"{what} count differs: {len(a)} became {len(b)}")


def check_same_except(a: str, b: str, field: Literal["chords", "rhythm", "endings"]) -> None:
    """Raise VariantError naming the first difference between two leads outside `field`. "rhythm" allows only the
    onsets and lengths of notes and rests; "chords" allows only the chord lines; "endings" allows only the pitch of the
    last sung note of a lyric line."""
    if field not in ("chords", "rhythm", "endings"):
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
        if [c.split() for c in chords_a] == [c.split() for c in chords_b]:
            raise VariantError("the draft is identical to the original: no chord differs")
        return
    _first_difference("chord bar", [c.split() for c in chords_a], [c.split() for c in chords_b])
    if field == "endings":
        last = {e[3]: i for i, e in enumerate(ev_a) if e[1] is not None}      # lyric line -> its last sung event
        held = [e if i not in last.values() else (e[0], None, *e[2:]) for i, e in enumerate(ev_a)]
        _first_difference("note or rest", held, [e if i not in last.values() else (e[0], None, *e[2:]) for i, e in enumerate(ev_b)])
        if ev_a == ev_b:
            raise VariantError("the draft is identical to the original: no ending differs")
        return
    sung_a, sung_b = [e for e in ev_a if e[1] is not None], [e for e in ev_b if e[1] is not None]
    for i, ((_, pa, sa, la), (_, pb, sb, lb)) in enumerate(zip(sung_a, sung_b)):
        for what, x, y in (("pitch", pa, pb), ("syllable", sa, sb), ("lyric line", la, lb)):
            if x != y:
                raise VariantError(f"{what} of note {i + 1} differs: {x!r} became {y!r}")
    if len(sung_a) != len(sung_b):
        raise VariantError(f"syllable count differs: {len(sung_a)} became {len(sung_b)}")
    if ev_a == ev_b:
        raise VariantError("the draft is identical to the original: no onset or length differs")
