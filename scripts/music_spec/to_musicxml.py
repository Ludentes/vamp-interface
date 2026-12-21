"""Export a song-spec draft to MusicXML: the vocal line with its lyric syllables (word-aware `syllabic`),
chord symbols, key, metre and tempo. MusicXML is what OpenUtau, MuseScore and most notation and
singing-synthesis tools import; the export is checked by reading it back with music21.

Melisma notes ("_" in the sidecar) carry no syllable; the syllable before them is extended.

Usage:
    uv run --no-project --with music21 --with numpy --with pronouncing \
        python -m scripts.music_spec.to_musicxml DRAFT.abc [...] --out DIR
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .harmony import KeySpec, analyse, m21_name, our_name
from .spec import QUALITY_INTERVALS, load_draft, syllable_tokens


def syllables_by_note(spec) -> dict[int, tuple[str, str]]:
    """id(first note of a syllable) -> (text, syllabic), syllabic in single/begin/middle/end."""
    toks = syllable_tokens(spec)
    syl = spec.lyrics.syllables if spec.lyrics else []
    out = {}
    if len(syl) != len(toks):  # unaligned draft: the sidecar's tokens, no word structure
        return {id(n): (t, "single") for t, n, _ in toks}
    for i, ((_, n, _), s) in enumerate(zip(toks, syl)):
        prev = syl[i - 1].word == s.word if i else False
        nxt = syl[i + 1].word == s.word if i + 1 < len(syl) else False
        kind = {(False, False): "single", (False, True): "begin", (True, True): "middle", (True, False): "end"}
        out[id(n)] = (s.text, kind[(prev, nxt)])
    return out


def to_score(spec):
    from music21 import harmony, key, meter, metadata, note, stream, tempo

    sc = stream.Score()
    sc.metadata = metadata.Metadata(title=spec.name)
    part = stream.Part(id="Vocal")
    part.partName = "Vocal"
    lyr = syllables_by_note(spec)
    keys = declared_keys(spec)
    last_meter = None
    for bi, (start, length, mtr) in enumerate(spec.bars):
        m = stream.Measure(number=bi + 1)
        for t0, k0 in keys:   # a key signature with its mode wherever a declared key starts in this bar
            if start - 1e-9 <= t0 < start + length - 1e-9:
                m.insert(t0 - start, key.Key(m21_name(k0.tonic), written_mode(k0)))
        if bi == 0:
            m.insert(0, tempo.MetronomeMark(number=spec.bpm, referent=note.Note(type="quarter")))
        groups = spec.metre_at(start).groups   # 5/4 as 3+2 is written <beats>3+2</beats>
        if (mtr, groups) != last_meter:
            m.insert(0, meter.TimeSignature(f"{groups or mtr[0]}/{mtr[1]}"))
            last_meter = (mtr, groups)
        end = start + length
        t = start
        for n in [n for n in spec.notes if n.onset < end - 1e-9 and n.onset + n.dur > start + 1e-9]:
            if n.onset > t + 1e-9:
                m.insert(t - start, note.Rest(quarterLength=n.onset - t))
            a, b = max(n.onset, start), min(n.onset + n.dur, end)
            x = note.Note(n.pitch, quarterLength=b - a)
            if n.onset < start - 1e-9 or n.onset + n.dur > end + 1e-9:  # crosses a barline: tie
                from music21 import tie
                x.tie = tie.Tie("stop" if n.onset + n.dur <= end + 1e-9 else
                                "start" if n.onset >= start - 1e-9 else "continue")
            if n.onset >= start - 1e-9 and id(n) in lyr:
                text, kind = lyr[id(n)]
                x.lyrics.append(note.Lyric(text=text, syllabic=kind, number=1))
            m.insert(a - start, x)
            t = b
        if end > t + 1e-9:
            m.insert(t - start, note.Rest(quarterLength=end - t))
        for c in spec.chords:
            if start - 1e-9 <= c.time < end - 1e-9:
                cs = chord_symbol(c)
                cs.writeAsChord = False
                m.insert(c.time - start, cs)
        part.append(m)
    sc.insert(0, part)
    return sc


def written_mode(k: KeySpec) -> str:
    """The mode MusicXML carries: harmonic and melodic minor are written as minor."""
    return "minor" if k.mode in ("harmonic_minor", "melodic_minor") else k.mode


def declared_keys(spec) -> list[tuple[float, KeySpec]]:
    """[(start in quarters, KeySpec)]: the draft's declared keys, the first at 0."""
    keys = [(float(t), k) for t, k in spec.keys]
    if not keys or keys[0][0] > 1e-9:
        keys.insert(0, (0.0, spec.key_at(0)))
    return keys


def musicxml_kind(c) -> str:
    """The MusicXML <kind> closest to our parse; extensions decide 9th/11th/13th, the text keeps the detail."""
    iv = c.intervals
    third = "major" if 4 in iv else "minor" if 3 in iv else None
    if 10 in iv or 11 in iv:
        if third == "minor" and 6 in iv and 7 not in iv and 10 in iv:
            return "half-diminished"
        if third == "minor" and 11 in iv:
            return "major-minor"
        if third == "major" and 8 in iv and 7 not in iv and 10 in iv and not iv & {1, 3, 6}:
            return "augmented-seventh"
        fam = "dominant" if 10 in iv and third != "minor" else "major" if 11 in iv else "minor"
        top = "13th" if 9 in iv else "11th" if 5 in iv and third != "major" or (5 in iv and fam == "major") else \
            "ninth" if 2 in iv else None
        if top:
            return f"{fam}-{top}"
        return {"dominant": "dominant", "major": "major-seventh", "minor": "minor-seventh"}[fam]
    if 9 in iv and 6 in iv and third == "minor":
        return "diminished-seventh"
    if 9 in iv and third:
        return f"{third}-sixth"
    if third == "minor":
        return "diminished" if 6 in iv and 7 not in iv else "minor"
    if third == "major":
        return "augmented" if 8 in iv and 7 not in iv else "major"
    return "suspended-second" if 2 in iv else "suspended-fourth" if 5 in iv else "power"


def chord_symbol(c):
    """music21's own reading when it understands the symbol and agrees with ours on the pitch classes;
    otherwise a chord symbol built from our parse (spec.parse_chord is the source of truth), with the closest
    MusicXML kind and labelled with the symbol as written, so a notation program shows G13sus4 or C6/9."""
    import re
    from music21 import harmony, pitch
    m = re.fullmatch(r"([A-G](?:bb|##|b|#)?)(.*?)(?:/([A-G](?:bb|##|b|#)?))?", c.symbol)
    root, text, bass = m.group(1), m.group(2), m.group(3)
    flat = lambda name: name[0] + name[1:].replace("b", "-")  # only the note's own flats, not b9 or b13
    try:
        cs = harmony.ChordSymbol(flat(root) + text + ("/" + flat(bass) if bass else ""))
        if {p.pitchClass for p in cs.pitches} == set(c.pcs):
            return cs
    except Exception:
        pass
    cs = harmony.ChordSymbol(root=pitch.Pitch(flat(root)), kind=musicxml_kind(c), kindStr=text)
    if bass:
        cs.bass(pitch.Pitch(flat(bass)))
    return cs


def check_roundtrip(spec, path: Path) -> list[str]:
    """Read the file back: same pitches, same total sounding length, same syllables in order, every declared
    key (tonic and mode) at its start, and every bar's meter with its beat groups where it changes."""
    from music21 import converter
    back = converter.parse(str(path))
    notes = [n for n in back.parts[0].recurse().notes if n.isNote]
    joined, problems = [], []
    for n in notes:
        if n.tie is not None and n.tie.type in ("stop", "continue") and joined:
            joined[-1][1] += float(n.quarterLength)
        else:
            joined.append([n.pitch.midi, float(n.quarterLength), [l.text for l in n.lyrics]])
    if [j[0] for j in joined] != [n.pitch for n in spec.notes]:
        problems.append("pitches differ after the round trip")
    if [round(j[1], 4) for j in joined] != [round(n.dur, 4) for n in spec.notes]:
        problems.append("durations differ after the round trip")
    want = [t for t, _ in syllables_by_note(spec).values()]
    got = [x for j in joined for x in j[2]]
    if got != want:
        problems.append(f"syllables differ after the round trip ({len(got)} vs {len(want)})")
    problems += key_problems(spec, back)
    problems += meter_problems(spec, back)
    return problems


def _label(ts: str, groups: str | None) -> str:
    return f"{ts} ({groups})" if groups else ts


def _read_meters(back) -> list[tuple[float, str]]:
    """[(offset in quarters, "5/4 (3+2)")] of the time signatures in the re-imported first part; music21 reads
    <beats>3+2</beats> as the summed signature "3/4+2/4"."""
    from music21 import meter
    out = []
    for ts in back.parts[0].recurse().getElementsByClass(meter.TimeSignature):
        parts = ts.ratioString.split("+")
        groups = "+".join(x.split("/")[0] for x in parts) if len(parts) > 1 else None
        out.append((float(ts.getOffsetInHierarchy(back.parts[0])), _label(f"{ts.numerator}/{ts.denominator}", groups)))
    return out


def meter_problems(spec, back) -> list[str]:
    """"meter at q{t}: declared {m}, read {m2}" for each bar whose meter or beat grouping changes (and the first)
    when the file does not carry that time signature, with its groups, at the bar's start."""
    read = _read_meters(back)
    problems, last = [], None
    for start, _, _ in spec.bars:
        m = spec.metre_at(start)
        if (m.ts, m.groups) == last:
            continue
        last = (m.ts, m.groups)
        got = next((name for off, name in read if abs(off - start) < 1e-6), "none")
        if got != _label(m.ts, m.groups):
            problems.append(f"meter at q{start:g}: declared {_label(m.ts, m.groups)}, read {got}")
    return problems


def _read_keys(back) -> list[tuple[float, str]]:
    """[(offset in quarters, "tonic mode")] of the key signatures in the re-imported first part."""
    from music21 import key
    out = []
    for ks in back.parts[0].recurse().getElementsByClass(key.KeySignature):
        mode = getattr(ks, "mode", None)
        name = f"{our_name(ks.tonic.name)} {mode}" if isinstance(ks, key.Key) else f"{ks.sharps} sharps, no mode"
        out.append((float(ks.getOffsetInHierarchy(back.parts[0])), name))
    return out


def key_problems(spec, back) -> list[str]:
    """"key at q{t}: declared {k}, read {k2}" for each declared key the file does not carry at its start."""
    read = _read_keys(back)
    problems = []
    for t, k in declared_keys(spec):
        want = f"{k.tonic} {written_mode(k)}"
        got = next((name for off, name in read if abs(off - t) < 1e-6), "none")
        if got != want:
            problems.append(f"key at q{t:g}: declared {k}, read {got}")
    return problems


def rebuilt_symbol(cs) -> str | None:
    """Our chord symbol rebuilt from a re-imported music21 ChordSymbol's pitches: its root and the quality whose
    interval set the pitch classes make exactly, "/bass" when the bass is not the root; None when none fits."""
    pcs = {p.pitchClass for p in cs.pitches}
    root = cs.root()
    rel = frozenset((pc - root.pitchClass) % 12 for pc in pcs)
    q = next((q for q, iv in QUALITY_INTERVALS.items() if frozenset(iv) == rel), None)
    if q is None:
        return None
    bass = cs.bass()
    return our_name(root.name) + q + ("" if bass is None or bass.name == root.name else "/" + our_name(bass.name))


def roundtrip_readings(spec, path: Path) -> list[str]:
    """Re-import the file, rebuild each chord from its exported pitches and read it with `analyse` under the
    declared key: "chord {i}: declared {figure}, read {figure2}" where the readings differ. Reported, not raised:
    the symbols travel in the sidecar, and MusicXML may drop a 13th's tensions."""
    from music21 import converter, harmony
    back = converter.parse(str(path))
    part = back.parts[0]
    css = [(float(cs.getOffsetInHierarchy(part)), cs) for cs in part.recurse().getElementsByClass(harmony.ChordSymbol)]
    declared = spec.readings()
    if len(css) != len(declared):
        return [f"chords: declared {len(declared)}, read {len(css)}"]
    out = []
    for first, prog in spec.progressions():
        n = len(prog.readings)
        syms = [rebuilt_symbol(cs) for _, cs in css[first:first + n]]
        if None in syms:
            out += [f"chord {first + j}: declared {prog.readings[j].figure}, read no chord symbol we spell"
                    for j, s in enumerate(syms) if s is None]
            continue
        back_prog = analyse(syms, prog.key, prog.style, prog.next_symbol)
        for j, (a, b) in enumerate(zip(prog.readings, back_prog.readings)):
            if a.figure != b.figure:
                out.append(f"chord {first + j}: declared {a.figure}, read {b.figure}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("drafts", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    bad = 0
    for d in a.drafts:
        spec = load_draft(d)
        path = Path(a.out) / f"{Path(d).parent.name}_{Path(d).stem}.musicxml"
        to_score(spec).write("musicxml", fp=str(path))
        problems = check_roundtrip(spec, path)
        bad += bool(problems)
        print(path, "ok" if not problems else "; ".join(problems))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
