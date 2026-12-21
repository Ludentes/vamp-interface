"""MIDI files of the symbolic route: the piano score (input to Pianist Transformer), the final piano part and the
vocal part (lyrics in OpenUtau's convention), both carrying the same tempo map."""
from __future__ import annotations

from pathlib import Path

TPB = 480


def time_signatures(bars=None) -> list[tuple[int, int, int]]:
    """[(tick, numerator, denominator)] at every bar whose meter differs from the bar before (Spec.bars:
    (start q, length q, (n, d))); None -> one 4/4 at tick 0, as before."""
    if not bars:
        return [(0, 4, 4)]
    out, last = [], None
    for start, _, meter in bars:
        if tuple(meter) != last:
            out.append((round(start * TPB), int(meter[0]), int(meter[1])))
            last = tuple(meter)
    return out


def write_score_midi(notes, pedal, bpm: float, path: Path, bars=None) -> None:
    import miditoolkit as mt
    mid = mt.MidiFile(ticks_per_beat=TPB)
    mid.tempo_changes = [mt.TempoChange(bpm, 0)]
    mid.time_signature_changes = [mt.TimeSignature(n, d, t) for t, n, d in time_signatures(bars)]
    inst = mt.Instrument(program=0, name="Piano")
    for n in notes:
        s = round(n.onset * TPB)
        e = max(s + 1, round((n.onset + n.dur) * TPB) - 1)
        inst.notes.append(mt.Note(velocity=int(n.vel), pitch=int(n.pitch), start=s, end=e))
    inst.notes.sort(key=lambda x: (x.start, x.pitch))
    for q, v in pedal:
        inst.control_changes.append(mt.ControlChange(64, v, max(0, round(q * TPB))))
    mid.instruments = [inst]
    mid.dump(str(path))


def read_tempos(path: Path) -> list[tuple[float, float]]:
    import miditoolkit as mt
    m = mt.MidiFile(str(path))
    return [(t.time / m.ticks_per_beat, float(t.tempo)) for t in m.tempo_changes]


def pedal_quality(path: Path, chord_times_q: list[float], window_q: float = 0.5) -> dict:
    """How the performed pedal treats chord changes: a change is clean when the pedal is lifted within
    `window_q` of it (so the old harmony does not blur into the new)."""
    import miditoolkit as mt
    m = mt.MidiFile(str(path))
    tpb = m.ticks_per_beat
    cc = sorted(((c.time / tpb, c.value) for i in m.instruments for c in i.control_changes if c.number == 64))
    lifts = [q for q, v in cc if v < 64]
    changes = [t for t in chord_times_q if t > 0]
    clean = sum(any(abs(l - t) <= window_q for l in lifts) for t in changes)
    return {"pedal_events": len(cc), "lifts": len(lifts), "chord_changes": len(changes), "clean_changes": clean,
            "clean_fraction": round(clean / len(changes), 3) if changes else None}


def write_piano(mapped_path: Path, tempos, out_path: Path, pedal=None) -> None:
    """The performed notes (score ticks, model velocities/durations/asynchrony) with our tempo map; the model's
    pedal unless `pedal` [(q, value)] is given."""
    import miditoolkit as mt
    m = mt.MidiFile(str(mapped_path))
    tpb = m.ticks_per_beat  # Pianist Transformer writes 500 ticks per beat
    m.tempo_changes = [mt.TempoChange(float(b), round(q * tpb)) for q, b in tempos]
    if pedal is not None:
        for inst in m.instruments:
            inst.control_changes = [c for c in inst.control_changes if c.number != 64]
        m.instruments[0].control_changes += [mt.ControlChange(64, v, max(0, round(q * tpb))) for q, v in pedal]
        m.instruments[0].control_changes.sort(key=lambda c: c.time)
    m.dump(str(out_path))


def write_vocal_midi(vocal, tempos, hints: dict[int, str], path: Path, bars=None) -> list[dict]:
    """One track: tempo map, time signatures (`bars`: Spec.bars; None = 4/4), and per note a UTF-8 lyric event then the note. The word's first
    note carries the word (plus "[phonemes]" when overridden), other syllables "+", melisma notes "+~",
    breaths "AP". Returns the written lyric per note."""
    import mido
    ev = []
    for q, b in tempos:
        ev.append((round(q * TPB), 0, mido.MetaMessage("set_tempo", tempo=round(60e6 / b))))
    for t, n, d in time_signatures(bars):
        ev.append((t, 0, mido.MetaMessage("time_signature", numerator=n, denominator=d)))
    ev.append((0, 0, mido.MetaMessage("track_name", name="Vocal")))
    written = []
    for i, v in enumerate(vocal):
        s, e = round(v.onset * TPB), round((v.onset + v.dur) * TPB)
        lyric = v.lyric
        if v.kind == "word" and v.word in hints:
            lyric = f"{v.lyric}[{hints[v.word]}]"
        written.append({"i": i, "onset_q": v.onset, "dur_q": v.dur, "pitch": v.pitch, "kind": v.kind,
                        "word": v.word, "line": v.line, "lyric": lyric})
        ev.append((s, 1, mido.MetaMessage("lyrics", text=lyric)))
        ev.append((s, 2, mido.Message("note_on", note=v.pitch, velocity=100)))
        ev.append((e, -1, mido.Message("note_off", note=v.pitch, velocity=0)))
    ev.sort(key=lambda x: (x[0], x[1]))
    mf = mido.MidiFile(ticks_per_beat=TPB, charset="utf-8")
    tr = mido.MidiTrack()
    last = 0
    for t, _, msg in ev:
        tr.append(msg.copy(time=t - last))
        last = t
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(tr)
    mf.save(str(path))
    return written
