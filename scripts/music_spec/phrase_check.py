"""Phrase checker: does each phrase of a melody sound like a finished sentence? Calibrated on real songs.

Theory (docs/research/2026-12-20-music-theory-basics.md, notes-motion.md *Diagnosis rules*): a phrase ends
with a cadence, so its last note is long or followed by a rest, falls on a beat, lands on a stable
scale degree (1, 3, 5) by step, over a tonic or dominant chord; phrases are a few bars long; the song ends
on 1, held, over I. Thresholds are not ours: every feature is measured on a corpus of real melodies
(phrase_corpus.py: Essen folk songs with their phrase lines, Bach chorales with their fermatas), and a
phrase is flagged when it sits where real phrases rarely do.

Durations are in beats, not seconds, so the corpus (no tempo) and our drafts compare; the beat follows
the metre (a dotted quarter in 6/8).

Usage:
    python -m scripts.music_spec.phrase_check DRAFT.abc [...] [--out REPORT.json]
Calibration: data/song_spec/phrase_calibration.json, written by phrase_corpus.py.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .harmony import KeySpec, name_pc

REPO = Path(__file__).resolve().parents[2]
CORPUS = REPO / "data/song_spec/phrase_corpus.json"            # full measurements, 14 MB, not in git
CALIBRATION = REPO / "data/song_spec/phrase_calibration.json"   # what the checker needs, in git


@dataclass
class PNote:
    beats: float      # duration in beats
    midi: int
    weight: float     # metric weight: 1 downbeat, 0.75 mid-bar, 0.5 beat, less between beats
    func: str | None = None  # chord under the note: "T" (I), "D" (V), "other", None if unknown


@dataclass
class Phrase:
    notes: list[PNote]
    rest_after: float  # beats of silence after the last note (None-safe: 0 at a phrase that runs on)
    bars: float        # length in bars, first onset to last note end


@dataclass
class Song:
    name: str
    key: KeySpec
    phrases: list[Phrase] = field(default_factory=list)


def degree(song: Song, midi: int) -> int | None:
    """The scale degree of a pitch in the song's key (harmony.KeySpec.degree): d when unaltered, 7 for a minor
    key's raised leading tone; None for any other chromatic note."""
    return _degree(song.key, midi % 12)


@lru_cache(maxsize=None)
def _degree(key: KeySpec, pc: int) -> int | None:
    d, alt = key.degree(60 + pc)
    if alt == 0 or (key.is_minor_third and d == 7 and alt == 1):
        return d
    return None


def phrase_features(song: Song, p: Phrase) -> dict:
    last = p.notes[-1]
    durs = np.array([n.beats for n in p.notes])
    step = abs(last.midi - p.notes[-2].midi) <= 2 if len(p.notes) > 1 else False
    return {
        "notes": len(p.notes),
        "bars": round(p.bars, 2),
        "final_beats": round(last.beats, 3),
        "final_held_beats": round(last.beats + min(p.rest_after, 4.0), 3),  # the note plus the breath after it
        "final_vs_median": round(last.beats / float(np.median(durs)), 3),
        # on a beat, not between beats: "strong" as downbeat or mid-bar fails 2/4 and 6/8 tunes, whose
        # phrases often end on beat 2 (review 2026-12-20: 15 % of real songs had no "strong" ending at all)
        "final_strong": last.weight >= 0.5,
        "final_degree": degree(song, last.midi),
        # 1, 3 or 5; no half-cadence credit, because the folk-song corpus has no chords to grant it with
        "final_stable": degree(song, last.midi) in (1, 3, 5),
        "approach_step": step,
        "final_func": last.func,
    }


def song_features(song: Song) -> dict:
    ph = [phrase_features(song, p) for p in song.phrases if len(p.notes) >= 2]
    notes = [n for p in song.phrases for n in p.notes]
    ints, leaps, grams = [], [], []
    for p in song.phrases:  # within a line only: a line's last note does not lead into the next line's first
        li = [b.midi - a.midi for a, b in zip(p.notes, p.notes[1:])]
        ints += li
        leaps += [(i, li[k + 1]) for k, i in enumerate(li[:-1]) if abs(i) >= 5]
        grams += [tuple(li[k:k + 3]) + tuple(round(n.beats, 2) for n in p.notes[k:k + 4])
                  for k in range(max(0, len(li) - 2))]
    last = ph[-1] if ph else {}
    fn = [f["final_func"] for f in ph if f["final_func"] is not None]
    out = {
        "phrases": len(ph),
        "median_phrase_bars": float(np.median([f["bars"] for f in ph])) if ph else 0.0,
        "median_final_held_beats": float(np.median([f["final_held_beats"] for f in ph])) if ph else 0.0,
        "share_final_strong": float(np.mean([f["final_strong"] for f in ph])) if ph else 0.0,
        "share_final_stable": float(np.mean([f["final_stable"] for f in ph])) if ph else 0.0,
        "share_approach_step": float(np.mean([f["approach_step"] for f in ph])) if ph else 0.0,
        "share_short_notes": float(np.mean([n.beats < 0.5 for n in notes])) if notes else 0.0,
        "share_steps": float(np.mean([abs(i) <= 2 for i in ints])) if ints else 0.0,
        "leap_recovery": float(np.mean([a * b < 0 for a, b in leaps])) if leaps else 1.0,
        "repetition": float(1 - len(set(grams)) / len(grams)) if grams else 0.0,
        "end_on_1": last.get("final_degree") == 1,
        "end_final_beats": last.get("final_beats", 0.0),  # the last note itself, without the end's silence
        "share_final_T_or_D": float(np.mean([f in ("T", "D") for f in fn])) if fn else None,
        "end_over_I": (last.get("final_func") == "T") if fn else None,
    }
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def from_spec(spec, name: str) -> Song:
    """A song-spec draft: one phrase per lyric line."""
    song = Song(name, spec.key_at(0))
    lines = spec.line_notes()
    onsets = sorted(n.onset for n in spec.notes)
    felt = spec.felt_onsets()  # pushed stressed syllables weigh what the beat they are felt on weighs
    for k in sorted(lines):
        ns = lines[k]
        pn = []
        for n in ns:
            beat = spec.beat_length(spec.bar_at(n.onset)[2])
            at = felt.get(id(n), n.onset)  # weight and harmonic function are read at the same (felt) position
            c = spec.chord_at(at)
            rel = (c.bass - name_pc(spec.key_at(at).tonic)) % 12 if c else None  # the bass note, as for the chorales
            func = None if c is None else "T" if rel == 0 else "D" if rel == 7 else "other"
            pn.append(PNote(n.dur / beat, n.pitch, spec.metric_weight(at), func))
        last = ns[-1]
        end = last.onset + last.dur
        later = [o for o in onsets if o >= end - 1e-9]
        beat = spec.beat_length(spec.bar_at(last.onset)[2])
        rest = ((later[0] - end) / beat) if later else 4.0  # the song's last note: the end is all breath
        bar_len = spec.bar_at(last.onset)[1]
        song.phrases.append(Phrase(pn, rest, (end - ns[0].onset) / bar_len))
    return song


# ---- calibration against the corpus -------------------------------------------------------------

RARE = 0.15  # flag a value when at most this share of real phrases (or songs) is at or below it

FLAGS = [  # (feature, direction, plain-language finding)
    ("final_held_beats", "low", "the line's last note is short and runs straight on (no held note, no breath)"),
    ("final_vs_median", "low", "the line's last note is shorter than the notes before it"),
    ("bars", "low", "the line is very short: a fragment rather than a phrase"),
]
SONG_SHARES = [
    ("share_final_strong", "lines that end on a beat (not between beats)"),
    ("share_final_stable", "lines that end on a stable note (1, 3 or 5)"),
    ("share_approach_step", "lines whose last note is reached by step"),
    ("share_final_T_or_D", "lines that end over the home or dominant chord"),
]
BOOL_FLAGS = [
    ("final_strong", "the line ends between beats"),
    ("final_stable", "the line ends on an unstable note (not 1, 3 or 5 of the key)"),
    ("approach_step", "the line's last note is reached by a leap, not a step"),
]


def calibrate(corpus: dict) -> dict:
    ph = [f for s in corpus["songs"] for f in s["phrase_features"]]
    cal = {}
    for feat, _, _ in FLAGS:
        v = np.array([f[feat] for f in ph], float)
        cal[feat] = {"median": float(np.median(v)), "sorted_sample": sorted_sample(v)}
    for feat, _ in BOOL_FLAGS:
        cal[feat] = {"rate": float(np.mean([f[feat] for f in ph]))}
    fn = [f["final_func"] for s in corpus["songs"] for f in s["phrase_features"] if f["final_func"]]
    cal["final_T_or_D"] = {"rate": float(np.mean([f in ("T", "D") for f in fn])) if fn else None}
    songs = [s["song_features"] for s in corpus["songs"]]
    cal["song"] = {}
    for k in songs[0]:
        v = [float(s[k]) for s in songs if isinstance(s.get(k), (int, float, bool)) and s.get(k) is not None]
        if v:  # 101 quantiles stand in for the distribution
            cal["song"][k] = sorted_sample(np.array(v))
    cal["sources"] = corpus.get("sources")
    cal["counts"] = {"songs": len(songs), "phrases": len(ph)}
    return cal


def sorted_sample(v: np.ndarray, n: int = 1000) -> list[float]:
    """An evenly spaced sample of the sorted values: keeps ties (unlike interpolated percentiles)."""
    v = np.sort(np.asarray(v, float))
    idx = np.linspace(0, len(v) - 1, min(n, len(v))).round().astype(int)
    return [round(float(x), 4) for x in v[idx]]


def share_at_or_below(sample: list[float], x: float) -> float:
    return float(np.mean(np.asarray(sample) <= x + 1e-9))


def load_calibration(path: Path = CALIBRATION) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def percentile(values: list[float], x: float) -> float:  # midrank percentile of x among the sample
    v = np.array(values, float)
    return round(100.0 * float(np.mean(v < x) + 0.5 * np.mean(v == x)), 1)


def check(song: Song, cal: dict) -> dict:
    findings = []
    phrases = []
    for k, p in enumerate(song.phrases):
        if len(p.notes) < 2:
            continue
        f = phrase_features(song, p)
        flags = []
        for feat, _, text in FLAGS:
            share = share_at_or_below(cal[feat]["sorted_sample"], f[feat])
            if share <= RARE:
                flags.append(f"{text} ({feat} {f[feat]:g}; real phrases: median {cal[feat]['median']:g}, "
                             f"{100 * share:.0f} % at or below this)")
        phrases.append({"line": k, **f, "flags": flags})
        findings += [f"line {k + 1}: {t}" for t in flags]
    sf = song_features(song)
    # yes/no habits are judged per song: real songs break each of them now and then (a quarter of real
    # phrases end with a leap), so one line proves nothing; a song that breaks a habit far more often does
    for feat, text in SONG_SHARES:
        v, ref = sf.get(feat), cal["song"].get(feat)
        if v is not None and ref and share_at_or_below(ref, v) <= RARE:
            findings.append(f"{text}: {100 * v:.0f} % of lines (real songs: median {100 * np.median(ref):.0f} %; "
                            f"{100 * share_at_or_below(ref, v):.0f} % of real songs this low)")
    if not sf["end_on_1"]:
        findings.append("the song does not end on the home note")
    if sf["end_over_I"] is False:
        findings.append("the song's last note is not over the home chord (an open, comma-like ending)")
    if share_at_or_below(cal["song"]["end_final_beats"], sf["end_final_beats"]) <= RARE:
        findings.append(f"the song stops on a short last note ({sf['end_final_beats']:g} beats; real songs: median "
                        f"{np.median(cal['song']['end_final_beats']):g})")
    pct = {k: percentile(cal["song"][k], float(v)) for k, v in sf.items()
           if k in cal["song"] and cal["song"][k] and isinstance(v, (int, float, bool)) and v is not None}
    flagged = sum(bool(p["flags"]) for p in phrases)
    return {"song": song.name, "phrases_flagged": f"{flagged}/{len(phrases)}",
            "share_phrases_ok": round(1 - flagged / len(phrases), 3) if phrases else 0.0,
            "findings": findings, "song_features": sf, "percentile_vs_real_songs": pct, "phrases": phrases}


def rests_inside_words(spec) -> list[str]:
    """ReLyMe's rule (muzic relyme/score, ported in relyme_score.py): no rest of half a beat or more between two
    syllables of one word. The only ReLyMe rule that caught what ours missed (yue2/en_s3 line 7 "a- / lerts";
    exp_output/song_spec/relyme/report.md)."""
    from .spec import syllable_tokens
    if spec.lyrics is None:
        return []
    syl = syllable_tokens(spec)
    if len(syl) != len(spec.lyrics.syllables):
        return []
    out = []
    for (t1, _, run1), (t2, n2, _), s1, s2 in zip(syl, syl[1:], spec.lyrics.syllables, spec.lyrics.syllables[1:]):
        end = run1[-1].onset + run1[-1].dur
        _, _, meter = spec.bar_at(n2.onset)
        if s1.word == s2.word and n2.onset - end >= 0.5 * spec.beat_length(meter) - 1e-9:
            out.append(f"line {s1.line + 1}: a rest of {n2.onset - end:g} quarters inside the word "
                       f"'{t1}-{t2}' breaks it")
    return out


def main(argv=None) -> int:
    from .spec import load_draft
    ap = argparse.ArgumentParser()
    ap.add_argument("drafts", nargs="+")
    ap.add_argument("--calibration", default=str(CALIBRATION))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    cal = load_calibration(Path(a.calibration))
    reports = []
    for d in a.drafts:
        spec = load_draft(d)
        r = check(from_spec(spec, d), cal)
        r["findings"] += rests_inside_words(spec)
        reports.append(r)
        print(f"\n{d}: {r['phrases_flagged']} lines flagged")
        for f in r["findings"]:
            print("  -", f)
    if a.out:
        Path(a.out).write_text(json.dumps(reports, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
