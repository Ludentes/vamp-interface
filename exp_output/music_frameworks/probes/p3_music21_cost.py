"""Probe: practical cost of music21 inside validators that run on every draft (CPU).
Measures import time, parse time and a full per-draft theory pass (key, Roman numerals for every chord symbol,
beat strength for every note, outer-voice checks melody vs chord bass) on our eight rated MusicXML drafts.
Run: CUDA_VISIBLE_DEVICES= nice -n 15 uv run --no-project --with music21==10.5.2 python -I p3_music21_cost.py <musicxml...>
"""
import json, pathlib, sys, time
t0 = time.perf_counter()
import music21  # noqa: E402
from music21 import chord, converter, harmony, roman, voiceLeading, note  # noqa: E402
t_import = time.perf_counter() - t0
rows = []
for path in sys.argv[1:]:
    t = time.perf_counter(); sc = converter.parse(path); t_parse = time.perf_counter() - t
    t = time.perf_counter()
    k = sc.analyze("key")
    cs = list(sc.recurse().getElementsByClass(harmony.ChordSymbol))
    rns = [roman.romanNumeralFromChord(chord.Chord(c.pitches), k, preferSecondaryDominants=True).figure for c in cs]
    notes = list(sc.recurse().notes)
    bs = [n.beatStrength for n in notes if isinstance(n, note.Note)]
    # outer voices: each melody note against the chord-symbol bass sounding at its onset, consecutive pairs
    flat = sc.flatten(); mel = [n for n in flat.notes if isinstance(n, note.Note)]
    def bass_at(o):
        prev = [c for c in cs if c.getOffsetBySite(flat) <= o] if cs else []
        return note.Note(prev[-1].bass()) if prev else None
    par = 0
    for a, b in zip(mel, mel[1:]):
        ba, bb = bass_at(a.getOffsetBySite(flat)), bass_at(b.getOffsetBySite(flat))
        if ba and bb:
            ba.octave = 3; bb.octave = 3
            q = voiceLeading.VoiceLeadingQuartet(a, b, ba, bb)
            par += bool(q.parallelFifth() or q.parallelOctave())
    t_an = time.perf_counter() - t
    rows.append(dict(draft=pathlib.Path(path).name, key=str(k), chords=len(cs), notes=len(bs), parallels=par,
                     parse_s=round(t_parse, 3), analysis_s=round(t_an, 3), roman=rns[:12]))
    print(rows[-1])
res = dict(music21=music21.__version__, import_s=round(t_import, 3), drafts=rows)
print("import", res["import_s"])
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
