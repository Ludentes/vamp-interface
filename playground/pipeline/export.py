"""Build directory + lead sheet -> the variant and song objects the page reads (`public/songs/<id>/song.json`).

Times are quarters from the start of the built song. Chord symbols, onsets and the sung line are the build's
(`logs/score.json`); Roman numerals and functions come from `scripts.music_spec.harmony`, in the key in force after
the build's transposition.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from playground.pipeline.variants import lead_spec
from scripts.music_spec.lyrics import norm
from scripts.music_spec.score_spec import gates
from scripts.music_spec.spec import Spec
from scripts.music_symbolic.score import build_song

SHARED = ("bpm", "metre", "sections", "bars", "length_q")   # moved to the top of song.json
MAX_STEM_BYTES = 3_000_000                                   # per variant, design *When things go wrong*
RUB_MIN_Q = 1.0                                              # a shorter clash passes by


class ExportError(ValueError):
    pass


def encode(src: Path, dst: Path) -> None:
    """Stereo AAC in .m4a, 128 kbit/s. ffmpeg's mp4 muxer writes an edit list that skips the encoder priming, so the
    sound starts where the source's does."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "2", "-c:a", "aac", "-b:a", "128k",
                        "-movflags", "+faststart", str(dst)], capture_output=True, text=True)
    if r.returncode != 0:
        raise ExportError(f"cannot encode {src}: {r.stderr[-800:]}")


def _stem(build_dir: Path, part: str) -> Path | None:
    found = sorted((build_dir / "final/stems").glob(f"*_{part}.flac"))
    return found[0] if found else None


def _write_stem(sources: list[Path], dst: Path, need_s: float) -> dict:
    """Sum the sources (stems are at mix level, so their sum is the mix) and encode. -> {file, length_s}."""
    mix, rate = None, None
    for src in sources:
        y, sr = sf.read(str(src), always_2d=True, dtype="float32")
        if mix is None:
            mix, rate = y, sr
        else:
            if sr != rate or len(y) != len(mix):
                raise ExportError(f"stems differ in length or rate: {sources}")
            mix = mix + y
    length = len(mix) / rate
    if length < need_s:
        raise ExportError(f"stem {sources[0].name} is cut short: {length:.2f} s for a {need_s:.2f} s song")
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "stem.wav"
        sf.write(wav, np.clip(mix, -1.0, 1.0), rate, subtype="PCM_24")
        encode(wav, dst)
    return {"file": dst.name, "length_s": round(length, 3)}


def _checks(draft: Spec, built: Spec) -> list[dict]:
    """The composer's gates on the draft, and every held sung note a semitone above a tone of the chord under it."""
    out = [{"en": f"Composer rule {name} is broken: {why}", "ru": f"Нарушено правило композитора {name}: {why}"}
           for name, why in gates(draft).items() if why]
    ends = [c.time for c in built.chords[1:]] + [built.end]
    for note in built.notes:
        for chord, end in zip(built.chords, ends):
            overlap = min(note.onset + note.dur, end) - max(note.onset, chord.time)
            pc = note.pitch % 12
            if overlap < RUB_MIN_Q - 1e-6 or pc in chord.pcs or (pc - 1) % 12 not in chord.pcs:
                continue
            at = max(note.onset, chord.time)
            bar = next(i for i, (s, l, _) in enumerate(built.bars) if s - 1e-9 <= at < s + l - 1e-9) + 1
            name = re.sub(r"-?\d+$", "", built.key_at(at).spell(note.pitch))
            out.append({"en": f"Bar {bar}: the sung {name} rubs against the chord {chord.symbol}.",
                        "ru": f"Такт {bar}: спетая нота {name} царапает аккорд {chord.symbol}."})
    return out


def export_variant(build_dir: Path, lead: Path, out: Path, variant_id: str, label: dict[str, str], changes: dict,
                   voice_from: dict | None = None) -> dict:
    """The variant object of the design's *Data the page reads*, its stems written into `out`. It also carries the
    SHARED fields, which export_song checks and lifts. `voice_from`: an exported variant whose voice stem this one
    reuses (the sung line must be the same; the build's own voice is then ignored)."""
    build_dir, out = Path(build_dir), Path(out)
    score = json.loads((build_dir / "logs/score.json").read_text(encoding="utf-8"))
    form = score["form"]
    draft = lead_spec(Path(lead).read_text(encoding="utf-8"), Path(lead).stem)
    song = build_song(draft, transpose=form["transpose_semitones"], accomp_rule=form["accomp_rule"])
    built = song.spec
    if [(c.time, c.symbol) for c in built.chords] != [(t, s) for t, s in score["chords"]] \
            or abs(song.end_q - form["song_quarters"]) > 1e-6:
        raise ExportError(f"the lead {lead} does not match the build {build_dir}")

    chords = [{"onset_q": c.time, "symbol": c.symbol, "roman": r.figure, "function": r.function}
              for c, r in zip(built.chords, built.readings())]

    syllables = iter(draft.lyrics.syllables)
    melody = []
    for v in score["vocal"]:
        if v["kind"] == "breath":
            continue
        syllable, stressed = "_", False
        if v["kind"] != "melisma":
            want = next(syllables, None)
            if want is None or want.text != norm(v["syllable"]):
                raise ExportError(f"the lyric file does not match the build at {v['syllable']!r}")
            syllable, stressed = v["syllable"], want.stressed
        melody.append({"onset_q": round(v["onset_q"], 4), "dur_q": round(v["dur_q"], 4), "pitch": v["pitch"],
                       "syllable": syllable, "stressed": stressed})
    if next(syllables, None) is not None:
        raise ExportError("the build sings fewer syllables than the lyric file has")

    sections = [{"name": name, "onset_q": t} for t, name in built.sections]
    if form["intro_quarters"]:
        sections.insert(0, {"name": "intro", "onset_q": 0.0})
    if form["outro_quarters"]:
        sections.append({"name": "outro", "onset_q": song.end_q - form["outro_quarters"]})

    bpm = int(score["bpm"])
    need_s = song.end_q * 60.0 / bpm
    out.mkdir(parents=True, exist_ok=True)
    band = [p for p in (_stem(build_dir, "piano"), _stem(build_dir, "drums")) if p]
    if not band:
        raise ExportError(f"no band stem in {build_dir}")
    stems = {"band": _write_stem(band, out / f"{variant_id}_band.m4a", need_s)}
    if voice_from is None:
        vocal = _stem(build_dir, "vocal")
        if vocal is None:
            raise ExportError(f"no voice stem in {build_dir}")
        stems["voice"] = _write_stem([vocal], out / f"{variant_id}_voice.m4a", need_s)
    else:
        if voice_from["melody"] != melody:
            raise ExportError(f"cannot reuse the voice of {voice_from['id']}: the sung line differs")
        stems["voice"] = dict(voice_from["stems"]["voice"])

    return {"id": variant_id, "label": label, "changes": changes, "chords": chords, "melody": melody,
            "stems": stems, "checks": _checks(draft, built),
            "bpm": bpm, "metre": score["meter"][0][1], "sections": sections, "bars": form["bars"],
            "length_q": song.end_q}


def export_song(song_id: str, variants: list[dict], steps: list[dict], out: Path,
                share_band_from: str | None) -> Path:
    """Write `out/song.json`. Refuses variants of unequal tempo or length: the player's sync depends on them."""
    out = Path(out)
    if not variants:
        raise ExportError("a song needs at least one variant")
    first = variants[0]
    for v in variants[1:]:
        for key in SHARED:
            if v[key] != first[key]:
                raise ExportError(f"variant {v['id']!r} has {key} {v[key]!r}, {first['id']!r} has {first[key]!r}")
    body = [{k: v[k] for k in v if k not in SHARED} for v in variants]
    if share_band_from is not None:
        band = next((v["stems"]["band"] for v in body if v["id"] == share_band_from), None)
        if band is None:
            raise ExportError(f"no variant {share_band_from!r} to take the band from")
        unused = {v["stems"]["band"]["file"] for v in body} - {band["file"]}
        body = [v | {"stems": v["stems"] | {"band": dict(band)}} for v in body]
        for name in unused:
            (out / name).unlink(missing_ok=True)
    for v in body:
        paths = [out / s["file"] for s in v["stems"].values()]
        missing = [p.name for p in paths if not p.is_file()]
        if missing:
            raise ExportError(f"variant {v['id']!r}: stem files missing: {missing}")
        size = sum(p.stat().st_size for p in paths)
        if size >= MAX_STEM_BYTES:
            raise ExportError(f"variant {v['id']!r}: {size / 1e6:.1f} MB of stems, the limit is 3 MB")
    song = {"id": song_id, **{k: first[k] for k in SHARED}, "variants": body, "steps": steps}
    path = out / "song.json"
    path.write_text(json.dumps(song, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def _seconds(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise ExportError(f"missing or unreadable file {path}: {r.stderr.strip()}")
    return round(float(r.stdout), 3)


def page_steps(run: Path, playable: dict[str, list[Path]], out: Path) -> list[dict]:
    """song.json's `steps[]`: the run record's text, and for each step the files under `out` the page can play."""
    steps = json.loads(Path(run).read_text(encoding="utf-8"))["steps"]
    return [{k: s[k] for k in ("id", "title", "chosen", "why", "alternatives")}
            | {"files": [{"file": Path(p).relative_to(out).as_posix(), "length_s": _seconds(p)}
                         for p in playable.get(s["id"], [])]} for s in steps]


def resolve(song: dict, path: str) -> object:
    """The value a lesson claim points at, e.g. `variants[0].chords[12].roman`; ExportError when it is absent."""
    if not re.fullmatch(r"\w+(\[\d+\])*(\.\w+(\[\d+\])*)*", path):
        raise ExportError(f"not a field path: {path!r}")
    value = song
    for name, index in re.findall(r"(\w+)|\[(\d+)\]", path):
        try:
            value = value[int(index)] if index else value[name]
        except (KeyError, IndexError, TypeError) as e:
            raise ExportError(f"{path!r}: no {index or name!r}") from e
    return value
