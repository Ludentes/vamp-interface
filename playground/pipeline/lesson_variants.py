"""The song's versions for the later lessons: major, two other phrase ends, no repeated figure, no contrasting middle, and
words on the wrong notes. Each builder changes one musical decision and refuses a lead it does not fit.

Unlike `variants.py`, some of these are composed by hand (`NEW_FIGURES`, `VERSE_IN_THE_MIDDLE`): the tables belong to
one tune, "The museum wakes", which is the same in both languages.
"""
from __future__ import annotations

import re
from pathlib import Path

from playground.pipeline.variants import VariantError, _chord_sources, arrival_pairs, lead_spec, with_open_endings
from scripts.music_spec.compose import parse_lead
from scripts.music_spec.harmony import name_pc, parse_key

REPO = Path(__file__).resolve().parents[2]
LESSON_BLUES = {lang: REPO / f"playground/pipeline/work/umka-blues{'-en' if lang == 'en' else ''}/song.lead"
                for lang in ("ru", "en")}
NOTE = re.compile(r"(?<!\S)([^\s:~]+):([A-G](?:bb|##|b|#)?\d):([\d/.]+)(?!\S)")
CHORD = re.compile(r"([A-G](?:bb|##|b|#)?)(.*)")

# (semitones above the tonic, kind) of a minor key's chord -> the same degree's chord in the major key.
MAJOR_FORM = {(0, "m7"): (0, "maj7"), (0, "m6"): (0, "6"), (2, "m7b5"): (2, "m7"), (3, "maj7"): (4, "m7"),
              (5, "m7"): (5, "maj7"), (7, "7"): (7, "7"), (8, "7"): (9, "m7"), (10, "7"): (11, "m7b5")}

# The verse's six lines with no figure coming back. The first line is the song's own: a figure can only be missed once it
# was heard. The last three notes of each second line are kept, so that every verse still comes home.
NEW_FIGURES = [
    None,
    "D5 C5 D5 C5 Bb4 C5 G4 A4 C5 D5 D5 C5 Bb4 A4 G4",
    "G4 A4 Bb4 C5 D5 C5 C5 A4 G4 Bb4 Eb5 C5 D5 C5 Bb4",
    "Bb4 Bb4 A4 G4 G4 Bb4 Eb5 D5 Eb5 C5 A4 C5 Bb4 A4 G4",
    "D5 Bb4 C5 D5 Eb5 D5 C5 A4 Bb4 C5 A4 C5 D5 D5 Bb4",
    "G4 Bb4 C5 D5 Eb5 D5 Bb4 A4 C5 A4 D5 C5 Bb4 A4 G4",
]
# The middle part's words and rhythm on the verse's tune: its line, a note longer than the verse's.
VERSE_IN_THE_MIDDLE = ["Bb4 G4 G4 D5 Bb4 Bb4 C5 A4 Bb4 G4 G4 C5 A4 A4 D5 Bb4",
                       "Bb4 G4 G4 D5 Bb4 Bb4 Eb5 C5 C5 A4 A4 D5 A4 A4 Bb4 G4"]


def differences(a: str, b: str) -> set[str]:
    """What differs between two leads: header, sections, words, keys, chords, rhythm, pitches."""
    (ha, sa, ea, ca, ka), (hb, sb, eb, cb, kb) = parse_lead(a), parse_lead(b)

    def key_of(head):
        return {k: v for k, v in head.items() if k != "key"}, head.get("key")

    def onsets(events):
        at, out = 0, []
        for units, pitch, _, _ in events:
            if pitch is not None:
                out.append((at, units))
            at += units
        return out, at

    sung = [[e for e in ev if e[1] is not None] for ev in (ea, eb)]
    pairs = {"header": (key_of(ha)[0], key_of(hb)[0]), "sections": (sa, sb), "keys": ((key_of(ha)[1], ka), (key_of(hb)[1], kb)),
             "words": tuple([(e[2], e[3]) for e in s] for s in sung), "pitches": tuple([e[1] for e in s] for s in sung),
             "chords": tuple([c.split() for c in cs] for cs in (ca, cb)), "rhythm": (onsets(ea), onsets(eb))}
    return {name for name, (x, y) in pairs.items() if x != y}


def _only(a: str, b: str, *may: str) -> str:
    found = differences(a, b)
    if found != set(may):
        raise VariantError(f"the change should touch {sorted(may)}, it touches {sorted(found)}")
    return b


def _lines(text: str):
    """(line index, section name, key text, line) for every line of the lead; the key is the one in force there."""
    section = key = None
    for i, raw in enumerate(text.splitlines(keepends=True)):
        if raw.startswith("% "):
            section = raw[2:].strip()
        declared = re.match(r"key:\s*(\S+)", raw)
        if declared:
            key = declared.group(1)
        yield i, section, key, raw


def _repitch(line: str, pitches: list[str]) -> str:
    found = NOTE.findall(line)
    if len(found) != len(pitches):
        raise VariantError(f"the tune written here has {len(pitches)} notes, the line {len(found)}: {line.strip()!r}")
    new = iter(pitches)
    return NOTE.sub(lambda m: f"{m.group(1)}:{next(new)}:{m.group(3)}", line)


def with_major(text: str) -> str:
    """Every section in a minor key moved to the major key on the same home note: its third, sixth and seventh notes go up
    a semitone, its chords take their major form. Sections in a major key stay."""
    out, moved = [], False
    for _, _, name, raw in _lines(text):
        key = parse_key(name) if name else None
        if key is None or not key.is_minor_third:
            out.append(raw)
            continue
        moved, home = True, name_pc(key.tonic)
        major = parse_key(name.removesuffix("m"))

        def chord(m):
            root, kind = CHORD.fullmatch(m.group()).groups()
            form = MAJOR_FORM.get(((name_pc(root) - home) % 12, kind))
            if form is None:
                raise VariantError(f"no major form is written for {m.group()} in {name}")
            return re.sub(r"-?\d+$", "", major.spell(60 + (home + form[0]) % 12)) + form[1]

        def note(m):
            letter, octave = m.group(2)[:-1], int(m.group(2)[-1])
            midi = 12 * (octave + 1) + name_pc(letter)
            return f"{m.group(1)}:{major.spell(midi + ((midi - home) % 12 in (3, 8, 10)))}:{m.group(3)}"

        if raw.startswith("key:"):
            raw = raw.replace(name, name.removesuffix("m"), 1)
        elif raw.startswith("chords:"):
            raw = "chords:" + re.sub(r"[^\s|]+", chord, raw[7:])
        else:
            raw = NOTE.sub(note, raw)
        out.append(raw)
    if not moved:
        raise VariantError("no part of this draft is in a minor key: there is nothing to change")
    return _only(text, "".join(out), "keys", "chords", "pitches")


def _ending_chords(text: str) -> dict:
    """{place of the home chord under each line that ends on the home note: (the dominant before it, the key)}."""
    spec, sources, out = lead_spec(text), _chord_sources(text), {}
    for i, j in arrival_pairs(spec):
        at, key = spec.chords[j].time, spec.key_at(spec.chords[j].time)
        end = next((c.time for c in spec.chords if c.time > at), spec.end)
        for n, after in zip(spec.notes, [*spec.notes[1:], None]):
            rests = after is None or after.onset - n.onset - n.dur >= 1
            if at <= n.onset < end and rests and (n.pitch - name_pc(key.tonic)) % 12 == 0:
                out[sources[j]] = (spec.chords[i].symbol, key)
    if not out:
        raise VariantError("no line ends at home in this draft: there is nothing to change")
    return out


def _put_chords(text: str, new: dict) -> str:
    lines = text.splitlines(keepends=True)
    for (li, _, start, end), chord in sorted(new.items(), reverse=True):   # right to left: columns stay valid
        lines[li] = lines[li][:start] + chord + lines[li][end:]
    return "".join(lines)


def with_half_close(text: str) -> str:
    """A comma for a full stop: each verse stays on its dominant, under the note next to home."""
    chords = {place: dominant for place, (dominant, _) in _ending_chords(text).items()}
    return _only(text, _put_chords(with_open_endings(text), chords), "chords", "pitches")


def with_surprise(text: str) -> str:
    """The voice comes home and the band does not: the chord on the sixth note of the key stands where home was."""
    def sixth(key):
        up, kind = (8, "maj7") if key.is_minor_third else (9, "m7")
        return re.sub(r"-?\d+$", "", key.spell(60 + (name_pc(key.tonic) + up) % 12)) + kind
    return _only(text, _put_chords(text, {p: sixth(key) for p, (_, key) in _ending_chords(text).items()}), "chords")


def without_motif(text: str) -> str:
    """The verses with a new tune in every line; rhythm, words, chords and the middle part stay."""
    out, tunes = [], iter(NEW_FIGURES)
    for _, section, _, raw in _lines(text):
        if section == "a" and NOTE.search(raw):
            tune = next(tunes, "")
            raw = raw if tune is None else _repitch(raw, tune.split())
        out.append(raw)
    if next(tunes, "end") != "end":
        raise VariantError(f"the tune written here is for {len(NEW_FIGURES)} verse lines, the draft has fewer")
    return _only(text, "".join(out), "pitches")


def with_same_middle(text: str) -> str:
    """The middle part (section b) on the verse's tune, chords and key; its words and rhythm stay."""
    lines = list(_lines(text))
    verse = next((raw for _, section, _, raw in lines if section == "a" and raw.startswith("chords:")), None)
    if verse is None or not any(section == "b" for _, section, _, _ in lines):
        raise VariantError("no verse and middle part in this draft: there is nothing to change")
    key, out, tunes = next(k for _, _, k, _ in lines if k), [], iter(VERSE_IN_THE_MIDDLE)
    half = "|".join(verse[7:].split("|")[:8]).rstrip()
    for _, section, _, raw in lines:
        if section == "b":
            if raw.startswith("key:"):
                raw = f"key: {key}\n"
            elif raw.startswith("chords:"):
                raw = f"chords:{half}\n"
            elif NOTE.search(raw):
                raw = _repitch(raw, next(tunes).split())
        out.append(raw)
    return _only(text, "".join(out), "keys", "chords", "pitches")


def with_wrong_stress(square: str) -> str:
    """The first half of each verse line with its syllables the wrong way round: the stressed one short, low and off the
    beat, the weak one long, high and on it. `square` is the version with every stress on a beat."""
    out, units = [], (1, 3, 1, 3, 1, 3, 1, 1)
    for _, section, _, raw in _lines(square):
        found = list(NOTE.finditer(raw))
        if section == "a" and found:
            first = found[:8]
            if sum(int(m.group(3)) for m in first) != 15 or not raw[first[-1].end():].startswith(" ~:1 "):
                raise VariantError(f"the first half of this line is not eight notes and a rest: {raw.strip()!r}")
            pitch = [m.group(2) for m in first]
            swapped = [pitch[i ^ 1] for i in range(8)]
            new = " ".join(f"{m.group(1)}:{p}:{u}" for m, p, u in zip(first, swapped, units))
            raw = f"~:1 {new}{raw[first[-1].end():]}"
        out.append(raw)
    return _only(square, "".join(out), "pitches", "rhythm")


def without_blue_notes(text: str) -> str:
    """Each low third of the blues moved to the nearest note of the major scale: up where the home chord sounds, down
    over the two others (there the note above would rub against the chord)."""
    spec = lead_spec(text)
    home = name_pc(spec.key_at(0).tonic)
    new = []
    for n in spec.notes:
        if (n.pitch - home) % 12 != 3:
            new.append(None)
            continue
        chord = [c for c in spec.chords if c.time <= n.onset + 1e-6][-1]
        new.append(n.pitch + (1 if (chord.root - home) % 12 == 0 else -1))
    major, notes = parse_key(spec.key_at(0).name.split()[0]), iter(new)

    def move(m):
        pitch = next(notes)
        return m.group() if pitch is None else f"{m.group(1)}:{major.spell(pitch)}:{m.group(3)}"
    return _only(text, "".join(NOTE.sub(move, raw) if not raw.startswith(("#", "%", "chords:")) else raw
                               for raw in text.splitlines(keepends=True)), "pitches")
