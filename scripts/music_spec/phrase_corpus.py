"""Measure real melodies for the phrase checker: Essen folk songs and Bach chorales (music21's corpus).

- Essen (EsAC in ABC, music21 corpus `essenFolksong`): sung folk songs; each line of a tune is one phrase
  as the collectors marked it. Tunes without a metre (M: none) are skipped (no strong beats to measure).
  No chords, so `final_func` is None.
- Bach chorales (music21 `corpus.chorales`): hymn melodies; a fermata in the soprano ends a phrase. The
  bass note under the fermata gives the chord function: 1 -> "T", 5 -> "D", else "other" (a root-position
  approximation, true for most chorale cadences).
Key: music21's Krumhansl-Schmuckler estimate (`analyze('key')`).
Known loss: a fermata on the second half of a tied note is dropped with the tie (10 of 2233 chorale
phrases merge with the next one); a chorale whose soprano holds a chord is skipped.

Usage (about 8 minutes):
    uv run --no-project --with music21 --with numpy python -m scripts.music_spec.phrase_corpus [--limit N]
Writes data/song_spec/phrase_corpus.json (not in git) and phrase_calibration.json (in git).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .harmony import our_name, parse_key
from .phrase_check import CALIBRATION, CORPUS, Phrase, PNote, Song, calibrate, phrase_features, song_features


def weight(n) -> float:
    ts = n.getContextByClass("TimeSignature")
    beat = float(n.beat)
    count = ts.beatCount if ts else 4
    if abs(beat - 1) < 1e-6:
        return 1.0
    if count % 2 == 0 and count >= 4 and abs(beat - (count / 2 + 1)) < 1e-6:
        return 0.75
    if abs(beat - round(beat)) < 1e-6:
        return 0.5
    return 0.25


def beat_q(n) -> float:
    ts = n.getContextByClass("TimeSignature")
    return float(ts.beatDuration.quarterLength) if ts else 1.0


def merge_ties(stream):
    """[(onset q from the start, dur q, midi or None, first music21 note)] with tied notes joined."""
    out = []
    for x in stream.recurse().notesAndRests:
        on, d = float(x.getOffsetInHierarchy(stream)), float(x.quarterLength)
        if x.isRest:
            out.append([on, d, None, x])
        elif x.tie is not None and x.tie.type in ("stop", "continue") and out and out[-1][2] == x.pitch.midi:
            out[-1][1] += d
        else:
            out.append([on, d, x.pitch.midi, x])
    return out


def to_song(name, key, phrases_items) -> Song:
    song = Song(name, parse_key(our_name(key.tonic.name) + ("m" if key.mode == "minor" else "")))
    for items, rest_after, func in phrases_items:
        notes = [it for it in items if it[2] is not None]
        if len(notes) < 2:
            continue
        pn = [PNote(d / beat_q(n), m, weight(n)) for _, d, m, n in notes]
        if func:
            pn[-1].func = func
        bar_q = notes[-1][3].getContextByClass("TimeSignature").barDuration.quarterLength
        span = notes[-1][0] + notes[-1][1] - notes[0][0]
        song.phrases.append(Phrase(pn, rest_after / beat_q(notes[-1][3]), span / float(bar_q)))
    return song


def essen(limit: int | None):
    from music21 import converter, corpus
    files = [p for p in corpus.getComposer("essenFolksong") if not Path(p).name.startswith("test")]
    n = 0
    for path in files:
        text = Path(path).read_text(encoding="latin-1")
        for tune in re.split(r"\n(?=X:)", text):
            head = [l for l in tune.splitlines() if re.match(r"^[A-Z]:", l)]
            body = [l for l in tune.splitlines() if l.strip() and not re.match(r"^[A-Z]:", l) and not l.startswith("%")]
            meter = next((l[2:].strip() for l in head if l.startswith("M:")), "none")
            if not body or meter.lower() == "none":
                continue
            try:
                s = converter.parse(tune, format="abc")
                items = merge_ties(s)
                counts = []
                hdr = "\n".join(l for l in head if l[0] in "XMLK")
                for line in body:
                    frag = converter.parse(hdr + "\n" + line, format="abc")
                    counts.append(len(merge_ties(frag)))
                if sum(counts) != len(items):
                    continue  # line split does not match the whole parse: skip the tune
                key = s.analyze("key")
                groups, i = [], 0
                for c in counts:
                    g = items[i:i + c]
                    i += c
                    while g and g[-1][2] is None:  # trailing rests belong to the breath, not the phrase
                        g = g[:-1]
                    nxt = next((j[0] for j in items[i:] if j[2] is not None), None)  # the next note, past rests
                    end = g[-1][0] + g[-1][1] if g else 0
                    groups.append((g, (nxt - end) if nxt is not None else 4.0 * beat_q(g[-1][3]) if g else 0, None))
                song = to_song(f"essen/{Path(path).stem}/{len(groups)}:{n}", key, [g for g in groups if g[0]])
                if song.phrases:
                    yield song
                    n += 1
            except Exception:
                continue
            if limit and n >= limit:
                return


def chorales(limit: int | None):
    from music21 import corpus, expressions
    n = 0
    for s in corpus.chorales.Iterator():
        try:
            parts = s.parts
            sop, bass = parts[0], parts[-1]
            items = merge_ties(sop)
            key = s.analyze("key")
            bass_items = merge_ties(bass)
            groups, cur = [], []
            for k, it in enumerate(items):
                cur.append(it)
                x = it[3]
                if x.isNote and any(isinstance(e, expressions.Fermata) for e in x.expressions):
                    end = it[0] + it[1]
                    nxt = next((j[0] for j in items[k + 1:] if j[2] is not None), None)
                    b = next((bi for bi in bass_items if bi[2] is not None and bi[0] <= it[0] + 1e-6 < bi[0] + bi[1]), None)
                    rel = (b[2] - key.tonic.pitchClass) % 12 if b else None
                    func = None if rel is None else "T" if rel == 0 else "D" if rel == 7 else "other"
                    groups.append((cur, (nxt - end) if nxt is not None else 4.0, func))
                    cur = []
            song = to_song(f"bach/{s.metadata.title or n}", key, groups)
            if len(song.phrases) >= 2:
                yield song
                n += 1
        except Exception:
            continue
        if limit and n >= limit:
            return


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="per collection, for a quick run")
    ap.add_argument("--out", default=str(CORPUS))
    a = ap.parse_args(argv)
    songs = []
    for src in (essen(a.limit), chorales(a.limit)):
        for song in src:
            songs.append({"name": song.name,
                          "phrase_features": [phrase_features(song, p) for p in song.phrases],
                          "song_features": song_features(song)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"sources": ["music21 essenFolksong (EsAC)", "music21 Bach chorales"],
                                       "songs": songs}, ensure_ascii=False), encoding="utf-8")
    corpus = json.loads(Path(a.out).read_text(encoding="utf-8"))
    CALIBRATION.write_text(json.dumps(calibrate(corpus), indent=1), encoding="utf-8")
    by = {}
    for s in songs:
        by.setdefault(s["name"].split("/")[0], []).append(s)
    for k, v in by.items():
        print(k, len(v), "songs,", sum(len(s["phrase_features"]) for s in v), "phrases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
