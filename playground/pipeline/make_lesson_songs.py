"""The two songs only lessons use, without steps: the blues (with and without blue notes) and one tune in three genres.

  .venv-music/bin/python -m playground.pipeline.make_lesson_songs [umka-blues umka-blues-en umka-genres umka-genres-en]

`work/<song>/lesson_song.json` names the sources. A blues version is a sung build under this song's own band, like the
versions of `make_song`. A genre version is a finished recording by the music model: one stem, no voice of its own."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import mido
import numpy as np
import pyloudnorm
import soundfile as sf

from playground.pipeline.export import ExportError, encode, export_song, export_variant, score_of
from playground.pipeline.make_song import REPO, SONGS, WORKS, built, respell

LOUDNESS, PEAK = -17.0, 0.95          # LUFS: no genre may win by being louder


def _write_run(work: Path, plan: dict) -> Path:
    path = work / "run.json"
    path.write_text(json.dumps({"song": {"title": plan["title"], "language": plan["language"]}, "steps": []},
                               ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def trimmed(score: dict, first: int, last: int) -> dict:
    """The score of bars `first` to `last` only, counted again from 1."""
    start, end = (first - 1) * 4.0, last * 4.0
    lost = [n for n in score["melody"] if n["onset_q"] < start or n["onset_q"] + n["dur_q"] > end + 1e-6]
    if lost:
        raise ExportError(f"bars {first}-{last} leave out {len(lost)} sung notes")
    moved = {key: [{**e, "onset_q": e["onset_q"] - start} for e in score[key] if start <= e["onset_q"] < end]
             for key in ("chords", "melody")}
    sections = [{**s, "onset_q": max(0.0, s["onset_q"] - start)} for s in score["sections"] if s["onset_q"] < end]
    return {**score, **moved, "sections": sections, "bars": last - first + 1, "length_q": end - start}


def recording_stem(source: Path, target: Path, need_s: float, start_s: float = 0.0) -> dict:
    """A finished recording at the shared loudness; refused when it ends before the song does."""
    y, rate = sf.read(source, always_2d=True)
    y = y[int(start_s * rate):]
    if len(y) / rate < need_s:
        raise ExportError(f"{source} is cut short: {len(y) / rate:.2f} s for a {need_s:.2f} s song")
    y = y[:int(need_s * rate)]
    y = y * 10 ** ((LOUDNESS - pyloudnorm.Meter(rate).integrated_loudness(y)) / 20)
    if np.abs(y).max() > PEAK:
        raise ExportError(f"{source}: too loud a peak at {LOUDNESS} LUFS")
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "x.wav"
        sf.write(wav, y, rate, subtype="PCM_24")
        encode(wav, target)
    return {"file": target.name, "length_s": round(len(y) / rate, 3)}


def take_problems(plan: dict, melody: list[dict]) -> list[str]:
    """Why the recordings are not one tune in several genres: read from the take records beside them."""
    takes = []
    for v in plan["variants"]:
        path = REPO / v["recording"]
        record = path.parents[2] / "takes" / f"{path.name.removesuffix('_00001.flac')}.json"
        takes.append(json.loads(record.read_text(encoding="utf-8")))
    problems = [f"the takes differ in {key}" for key in ("guide", "seed", "lyrics", "bpm", "strength", "noise_start")
                if len({str(t[key]) for t in takes}) > 1]
    if [t["caption"] for t in takes] != [v["id"] for v in plan["variants"]]:
        problems.append("a take was made from another genre's description")
    if Path(takes[0]["lyrics_file"]).resolve() != (REPO / plan["lyrics"]).resolve():
        problems.append("the takes sing other words")
    sung = [m.note for track in mido.MidiFile(takes[0]["score_midi"]).tracks for m in track
            if m.type == "note_on" and m.velocity]
    if sung != [n["pitch"] for n in melody]:
        problems.append("the guide sang other notes than the page shows")
    return problems


class _Work:
    """What `built` needs of a recipe."""
    def __init__(self, work: Path, voice_config: Path):
        self.work, self.voice_config = work, voice_config


def blues(plan: dict, work: Path, out: Path) -> list[dict]:
    made, first = [], None
    for v in plan["variants"]:
        source = REPO / v["lead"]
        lead = work / "builds/drafts" / source.name          # the build writes beside its draft
        lead.parent.mkdir(parents=True, exist_ok=True)
        lead.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        build = built(_Work(work, REPO / plan["voice_config"]), v["id"], lead, REPO / v["sung"])
        made.append(export_variant(build, source, out, v["id"], v["label"], v.get("changes", {}), original_lead=first))
        first = first or source
    return made


def genres(plan: dict, work: Path, out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    score = score_of(REPO / plan["sung"], REPO / plan["lead"])
    problems = take_problems(plan, score["melody"])
    if problems:
        raise ExportError("; ".join(problems))
    first, last = plan["bars"]               # without the guide's band the model stays silent outside the singing
    score, q = trimmed(score, first, last), 60 / score["bpm"]
    need, start = score["length_q"] * q, (first - 1) * 4 * q
    return [{"id": v["id"], "label": v["label"], "changes": v["changes"], **score,
             "stems": {"band": recording_stem(REPO / v["recording"], out / f"{v['id']}.m4a", need, start)}, "checks": []}
            for v in plan["variants"]]


def make(song_id: str) -> Path:
    work, out = WORKS / song_id, SONGS / song_id
    plan = json.loads((work / "lesson_song.json").read_text(encoding="utf-8"))
    needed = [REPO / (v["recording"] if "recording" in v else f"{v['sung']}/audio/vocal_dry.wav") for v in plan["variants"]]
    if missing := [str(p) for p in needed if not p.is_file()]:
        raise SystemExit(f"make_lesson_songs: {song_id}: no audio at {', '.join(missing)} (it is not in git)")
    made = {"blues": blues, "genres": genres}[plan["kind"]](plan, work, out)
    lyrics = (REPO / plan["lyrics"]).read_text(encoding="utf-8")
    for variant in made:
        respell(variant["melody"], lyrics)
    share = [v["id"] for v in made] if plan["kind"] == "blues" else None
    return export_song(song_id, made, [], out, share, run=_write_run(work, plan))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="export the songs only lessons use")
    parser.add_argument("songs", nargs="*", default=["umka-blues", "umka-blues-en", "umka-genres", "umka-genres-en"])
    for name in parser.parse_args().songs:
        print(make(name))
