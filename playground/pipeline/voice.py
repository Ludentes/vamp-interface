"""One sung line in two recordings: keep the first, and take from the second only the phrases whose notes changed.

The singing program performs a line anew every time, so two builds differ everywhere. A lesson that changes three notes
must not also change the performance."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

FRAME_S, FADE_S, RAMP_S = 0.01, 0.01, 0.05
QUIET_DB = -25.0       # a cut must be this far under the voice's own level, in both recordings


class SpliceError(ValueError):
    pass


def _sung(score: dict) -> list[dict]:
    return [v for v in score["vocal"] if v["kind"] != "breath"]


def _quiet_point(voices: list[np.ndarray], sr: int, start_s: float, end_s: float) -> int:
    """The sample in [start_s, end_s] where the louder of the voices is quietest."""
    size = int(FRAME_S * sr)
    at = range(max(0, int(start_s * sr)), max(1, int(end_s * sr) - size), size)
    level = [max(np.sqrt(np.mean(v[i:i + size] ** 2)) / np.sqrt(np.mean(v ** 2)) for v in voices) for i in at]
    if not level or 20 * np.log10(min(level) + 1e-9) > QUIET_DB:
        raise SpliceError(f"no silence to cut in between {start_s:.2f} and {end_s:.2f} s")
    return at[int(np.argmin(level))] + size // 2


def splice(first: np.ndarray, second: np.ndarray, sr: int, score: dict, changed_score: dict) -> tuple[np.ndarray, list]:
    """-> (the first voice with the changed phrases of the second, [(start, end) in samples])."""
    a, b, q = _sung(score), _sung(changed_score), 60.0 / score["bpm"]
    if first.shape != second.shape or [(n["onset_q"], n["dur_q"], n["syllable"]) for n in a] != \
            [(n["onset_q"], n["dur_q"], n["syllable"]) for n in b]:
        raise SpliceError("the two recordings differ in length, timing or words")
    phrases = [[0]]
    for i in range(1, len(a)):
        if a[i]["onset_q"] - a[i - 1]["onset_q"] - a[i - 1]["dur_q"] > 0.4:
            phrases.append([])
        phrases[-1].append(i)
    out, places = first.copy(), []
    for p in phrases:
        if all(a[i]["pitch"] == b[i]["pitch"] for i in p):
            continue
        if any(a[i]["pitch"] != b[i]["pitch"] for i in p[:-1]):
            raise SpliceError("more than the last note of a phrase changed")
        before = (a[p[0] - 1]["onset_q"] + a[p[0] - 1]["dur_q"]) * q if p[0] else 0.0
        after = a[p[-1] + 1]["onset_q"] * q if p[-1] + 1 < len(a) else None
        start = _quiet_point([first, second], sr, before, a[p[0]]["onset_q"] * q)
        end = len(first) if after is None else _quiet_point(
            [first, second], sr, (a[p[-1]]["onset_q"] + a[p[-1]]["dur_q"]) * q, after)
        mix = np.zeros(len(first))
        mix[start:end] = 1.0
        half = int(FADE_S * sr) // 2              # each fade lies inside the silent frame it is centred on
        i = max(0, start - half)
        mix[i:start + half] = np.linspace(0, 1, start + half - i)
        if end < len(first):
            mix[end - half:end + half] = np.linspace(1, 0, 2 * half)
        # The changed note is as loud as the one it replaces, or the ear compares loudness.
        on, off = (int(t * q * sr) for t in (a[p[-1]]["onset_q"], a[p[-1]]["onset_q"] + a[p[-1]]["dur_q"]))
        ramp = int(RAMP_S * sr)
        gain = np.ones(len(first))
        gain[on:] = np.sqrt(np.mean(first[on:off] ** 2) / np.mean(second[on:off] ** 2))
        gain[on - ramp:on] = np.linspace(1, gain[on], ramp)
        out = out * (1 - mix[:, None]) + second * (mix * gain)[:, None]
        places.append((start, end))
    if not places:
        raise SpliceError("no sung note changed")
    return out, places


def spliced_base(base: Path, changed: Path, out: Path) -> Path:
    """A sung build as `build_band` reads it (key and dry vocal), sung by `base` except the phrases `changed` changes."""
    scores = [json.loads((p / "logs/score.json").read_text(encoding="utf-8")) for p in (base, changed)]
    (first, sr), (second, other_sr) = (sf.read(p / "audio/vocal_dry.wav", always_2d=True) for p in (base, changed))
    if sr != other_sr or scores[0]["form"]["transpose_semitones"] != scores[1]["form"]["transpose_semitones"]:
        raise SpliceError(f"{base} and {changed} differ in key or sample rate")
    voice, places = splice(first, second, sr, *scores)
    for folder in ("logs", "audio"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(changed / "logs/score.json", out / "logs/score.json")
    sf.write(out / "audio/vocal_dry.wav", voice, sr, subtype="PCM_16")
    print(f"voice of {out.name}: changed phrases at", ", ".join(f"{s / sr:.2f}-{e / sr:.2f} s" for s, e in places))
    return out
