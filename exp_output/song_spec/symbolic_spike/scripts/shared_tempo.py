"""Symbolic spike, step 3c/4a: one shared rubato tempo map for piano and vocal.

Pianist Transformer picks its own global tempo (probe_pt_tempo.json: a 66-bpm score comes back at ~120-130
quarter-bpm), so its map is rescaled to the spec's bpm: every tempo is multiplied by one factor so the verse
lasts exactly as long as at the spec bpm. The rubato shape (relative tempo curve) is kept as the model made it.

Writes into PROJECT:
  piano_shared.mid          map_midi notes/velocities/pedal (score ticks) + the rescaled tempo map
  vocal_shared.mid          vocal melody + lyric meta events (OpenUtau convention: word on the first note,
                            "+" on the following notes of the word) + the same tempo map
  verse_bar_tempo.musicxml  verse.musicxml with one <sound tempo> per bar (bar-mean of the shared map): the most
                            the MusicXML importer can carry (it reads one tempo per measure)
  shared_tempo.json         factor, tempo list, expected onset seconds per vocal note and per piano note

  uv run --no-project --with miditoolkit --with numpy python shared_tempo.py PROJECT
"""
import copy
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import miditoolkit as mt
import numpy as np


def q_to_sec_fn(tempos_q_bpm):
    """tempos: list of (quarter, bpm) sorted. Returns f(q) -> seconds."""
    qs = np.array([q for q, _ in tempos_q_bpm])
    bpms = np.array([b for _, b in tempos_q_bpm])
    acc = np.concatenate([[0.0], np.cumsum(np.diff(qs) * 60.0 / bpms[:-1])])

    def f(q):
        i = int(np.searchsorted(qs, q, side="right") - 1)
        i = max(i, 0)
        return float(acc[i] + (q - qs[i]) * 60.0 / bpms[i])
    return f


def main(project: Path) -> int:
    score = json.loads((project / "verse_score.json").read_text())
    bpm0, end_q = score["bpm"], score["end_q"]
    mapped = mt.MidiFile(str(project / "piano_mapped.mid"))
    tpb = mapped.ticks_per_beat
    raw = [(t.time / tpb, float(t.tempo)) for t in mapped.tempo_changes]
    f_raw = q_to_sec_fn(raw)
    factor = f_raw(end_q) / (end_q * 60.0 / bpm0)
    shared = [(q, b * factor) for q, b in raw]
    f = q_to_sec_fn(shared)

    piano = copy.deepcopy(mapped)
    piano.tempo_changes = [mt.TempoChange(b, round(q * tpb)) for q, b in shared]
    piano.dump(str(project / "piano_shared.mid"))

    # Vocal MIDI, same tpb and tempo map; written with mido so lyrics are UTF-8 and sit in the note track
    # (OpenUtau reads LyricEvents from the same track chunk as the notes and detects the text encoding).
    import mido
    words = {}
    for n in score["notes"]:
        words.setdefault(n["word"], []).append(n)
    ev = []  # (tick, order, msg)
    for q, b in shared:
        ev.append((round(q * tpb), 0, mido.MetaMessage("set_tempo", tempo=round(60e6 / b))))
    ev.append((0, 0, mido.MetaMessage("time_signature", numerator=4, denominator=4)))
    ev.append((0, 0, mido.MetaMessage("track_name", name="Vocal")))
    for n in score["notes"]:
        s, e = round(n["onset_q"] * tpb), round((n["onset_q"] + n["dur_q"]) * tpb)
        grp = words[n["word"]]
        text = "".join(x["syllable"] for x in grp) if n is grp[0] else "+"
        ev.append((s, 1, mido.MetaMessage("lyrics", text=text)))
        ev.append((s, 2, mido.Message("note_on", note=n["pitch"], velocity=100)))
        ev.append((e, -1, mido.Message("note_off", note=n["pitch"], velocity=0)))
    ev.sort(key=lambda x: (x[0], x[1]))
    mf = mido.MidiFile(ticks_per_beat=tpb, charset="utf-8")
    tr = mido.MidiTrack()
    last = 0
    for t, _, m in ev:
        tr.append(m.copy(time=t - last))
        last = t
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(tr)
    mf.save(str(project / "vocal_shared.mid"))

    # MusicXML with one tempo per bar (bar mean of the shared map).
    tree = ET.parse(project / "verse.musicxml")
    measures = list(tree.iter("measure"))
    bar_bpm = []
    for i, m in enumerate(measures):
        q0, q1 = 4.0 * i, 4.0 * (i + 1)
        b = 60.0 * 4.0 / (f(q1) - f(q0))
        bar_bpm.append(b)
        for d in list(m.findall("direction")):
            if d.find("sound") is not None and d.find("sound").get("tempo"):
                m.remove(d)
        d = ET.Element("direction", placement="above")
        dt = ET.SubElement(d, "direction-type")
        ET.SubElement(dt, "words").text = f"q={b:.2f}"
        ET.SubElement(d, "sound", tempo=f"{b:.4f}")
        idx = next((j for j, c in enumerate(list(m)) if c.tag in ("note", "harmony")), len(m))
        m.insert(idx, d)
    tree.write(project / "verse_bar_tempo.musicxml", encoding="UTF-8", xml_declaration=True)

    piano = mt.MidiFile(str(project / "piano_shared.mid"))
    t2s = piano.get_tick_to_time_mapping()
    out = {
        "spec_bpm": bpm0, "pt_global_factor": factor,
        "pt_raw_bpm_median": float(np.median([b for _, b in raw])),
        "shared_bpm": {"median": float(np.median([b for _, b in shared])), "min": min(b for _, b in shared),
                        "max": max(b for _, b in shared)},
        "tempo_changes": [{"quarter": q, "bpm": b} for q, b in shared],
        "bar_bpm": bar_bpm,
        "vocal_expected": [{"i": i, "onset_q": n["onset_q"], "sec": f(n["onset_q"]),
                            "end_sec": f(n["onset_q"] + n["dur_q"]), "pitch": n["pitch"],
                            "flat_sec": n["onset_q"] * 60.0 / bpm0} for i, n in enumerate(score["notes"])],
        "piano_expected": sorted({round(float(t2s[n.start]), 4) for n in piano.instruments[0].notes}),
        "piano_score_onsets_q": sorted({n.start / tpb for n in piano.instruments[0].notes}),
        "duration_sec": f(end_q),
    }
    (project / "shared_tempo.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ("pt_global_factor", "pt_raw_bpm_median", "shared_bpm", "duration_sec")}))
    print("bar bpm", [round(b, 1) for b in bar_bpm])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
