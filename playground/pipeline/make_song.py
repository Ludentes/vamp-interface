"""Export the lessons' song `public/songs/umka-jazz`: `original`, `square`, `dominant-iv`, `dominant-i`.

    .venv-music/bin/python -m playground.pipeline.make_song

The sung builds of the original and the square draft come from the pipeline run of 2026-12-23 and are only read: their
dry vocal and key are reused, and every band is built here. The dominant variants keep the melody, so they keep the
original's voice. The step texts a
visitor reads are `work/umka-jazz/steps/`; the run record is `work/umka-jazz/run.json`.

The last step, "The finished recording", appears once its audio is given:

    .venv-music/bin/python -m playground.pipeline.make_song --recording PATH

The path is kept in `work/umka-jazz/recording.txt`, so later runs need no option.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from playground.pipeline.export import encode, export_song, export_variant, page_steps
from playground.pipeline.make_test_song import build_band
from playground.pipeline.render_steps import render_midi_steps
from playground.pipeline.run_record import write_run
from playground.pipeline.variants import check_same_except, with_dominant

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "playground/pipeline/work/umka-jazz"
OUT = REPO / "playground/public/songs/umka-jazz"
REWRITE = REPO / "exp_output/fundamentals_acceptance/jazz_rewrite"
RUN = REPO / "exp_output/pipeline_runs/2026-12-23-jazz/builds"
LEAD, SQUARE = REWRITE / "jazz_ru_v5.lead", REWRITE / "jazz_ru_v5_square.lead"
BASE, SQUARE_BUILD = RUN / "jazz_ru_v5", RUN / "jazz_ru_v5_square"


def _label(en: str, ru: str) -> dict[str, str]:
    return {"en": en, "ru": ru}


def built(name: str, lead: Path, base: Path) -> Path:
    """This song's own band for `lead` (today's composer), under the dry vocal of the sung build `base`."""
    build_dir = WORK / "builds" / name
    build_band(lead, build_dir, base)
    return build_dir


def variants() -> list[dict]:
    text = LEAD.read_text(encoding="utf-8")
    check_same_except(text, SQUARE.read_text(encoding="utf-8"), "rhythm")
    drafts = WORK / "drafts"
    drafts.mkdir(parents=True, exist_ok=True)
    copies = {}
    for name, source in (("original", LEAD), ("square", SQUARE)):   # the build writes beside its draft
        copies[name] = WORK / "builds/drafts" / source.name   # git-ignored: they only repeat the sources
        copies[name].parent.mkdir(parents=True, exist_ok=True)
        copies[name].write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    original = export_variant(built("original", copies["original"], BASE), LEAD, OUT, "original",
                              _label("As written", "Как написано"), {})
    square = export_variant(built("square", copies["square"], SQUARE_BUILD), SQUARE, OUT, "square",
                            _label("All stresses on beats", "Все ударения на долях"),
                            {"decision": "rhythm", "from": "off the beat", "to": "on the beat"}, original_lead=LEAD)
    out = [original, square]
    for to, name, label in (("IV", "dominant-iv", _label("No strong pull (subdominant)", "Без сильной тяги (субдоминанта)")),
                            ("I", "dominant-i", _label("Home comes early", "Дом раньше времени"))):
        lead = drafts / f"jazz_ru_v5_{name.replace('-', '_')}.lead"
        lead.write_text(with_dominant(text, to), encoding="utf-8")
        out.append(export_variant(built(name, lead, BASE), lead, OUT, name, label,
                                  {"decision": "dominant", "from": "V", "to": to},
                                  voice_from=original, original_lead=LEAD))
    return out


def recording(given: str | None, work: Path = WORK) -> Path | None:
    """The finished recording: `given` (then remembered in `work/recording.txt`) or the remembered one."""
    note = work / "recording.txt"
    if given is None and not note.is_file():
        return None
    path = Path(given) if given is not None else Path(note.read_text(encoding="utf-8").strip())
    path = path if path.is_absolute() else (REPO / path if given is None else path.resolve())
    if not path.is_file():
        raise FileNotFoundError(f"the finished recording is not there: {path}")
    if given is not None:
        note.write_text(f"{path.relative_to(REPO) if path.is_relative_to(REPO) else path}\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="export the lessons' song")
    parser.add_argument("--recording", help="audio of the finished recording: adds the last step")
    given = parser.parse_args(argv).recording
    try:
        take = recording(given)
        for build_dir in (BASE, SQUARE_BUILD):
            if not (build_dir / "audio/vocal_dry.wav").is_file():
                raise FileNotFoundError(f"no sung build at {build_dir}")
    except FileNotFoundError as e:
        raise SystemExit(f"make_song: {e}\nThe export needs the sung builds and the finished recording. They are not in "
                         "git: they are only on the computer where the song was made.") from None
    made = variants()
    original = made[0]
    own = WORK / "builds/original"
    midi = render_midi_steps(own, OUT / "steps")
    master = own / "final" / f"{LEAD.stem}.flac"   # the build names its files after the draft
    encode(master, OUT / "steps/sung.m4a")
    band, voice = OUT / original["stems"]["band"]["file"], OUT / original["stems"]["voice"]["file"]
    playable = {"key_and_chords": [midi["chords"]], "rhythm_picture": [midi["rhythm"]], "melody": [midi["melody"]],
                "band": [band], "voice": [voice], "sung_guide": [OUT / "steps/sung.m4a"]}
    stems = own / "final/stems"
    artefacts = {"idea_and_form": [], "key_and_chords": [LEAD, midi["chords"]], "rhythm_picture": [SQUARE, midi["rhythm"]],
                 "lyrics": [REWRITE / "umka_jazz_v5.ru.txt"], "melody": [midi["melody"]],
                 "band": [stems / f"{LEAD.stem}_piano.flac", stems / f"{LEAD.stem}_drums.flac"],
                 "voice": [stems / f"{LEAD.stem}_vocal.flac"], "sung_guide": [master]}
    meta = {"title": _label("The museum wakes", "Музей просыпается"), "language": "ru", "style": "jazz_standard",
            "key": "Em", "bpm": original["bpm"], "metre": original["metre"],
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                                     check=True).stdout.strip()}
    folders = [WORK / "steps"]
    if take:
        encode(take, OUT / "steps/recording.m4a")
        playable["recording"] = [OUT / "steps/recording.m4a"]
        artefacts["recording"] = [take]
        folders.append(WORK / "final")
    record = write_run(WORK, meta, folders, artefacts)
    print(export_song("umka-jazz", made, page_steps(record, playable, OUT), OUT, ["original", "square"], run=record))


if __name__ == "__main__":
    main()
