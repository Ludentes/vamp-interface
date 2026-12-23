"""Export the lessons' song `public/songs/umka-jazz`: `original`, `square`, `dominant-iv`, `dominant-i`.

    .venv-music/bin/python -m playground.pipeline.make_song

The sung builds of the original and the square draft come from the pipeline run of 2026-12-23 and are only read. The
dominant variants keep the melody, so they keep the original's voice: only their bands are built. The run record is
`work/umka-jazz/run.json`. To add a step (the ACE cover, say): a step file in `work/umka-jazz/steps/` and its files in
`playable` in `main`, copied or encoded into `OUT/steps/`.
"""
from __future__ import annotations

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


def variants() -> list[dict]:
    text = LEAD.read_text(encoding="utf-8")
    check_same_except(text, SQUARE.read_text(encoding="utf-8"), "rhythm")
    original = export_variant(BASE, LEAD, OUT, "original", _label("As written", "Как написано"), {})
    square = export_variant(SQUARE_BUILD, SQUARE, OUT, "square", _label("Stresses on the beat", "Ударения точно в долю"),
                            {"decision": "rhythm", "from": "off the beat", "to": "on the beat"}, original_lead=LEAD)
    out = [original, square]
    for to, name, label in (("IV", "dominant-iv", _label("Home, gently", "Домой мягко")),
                            ("I", "dominant-i", _label("Home early", "Дом раньше времени"))):
        lead = WORK / "drafts" / f"jazz_ru_v5_{name.replace('-', '_')}.lead"
        lead.parent.mkdir(parents=True, exist_ok=True)
        lead.write_text(with_dominant(text, to), encoding="utf-8")
        build_dir = WORK / "builds" / name
        build_band(lead, build_dir, BASE)
        out.append(export_variant(build_dir, lead, OUT, name, label, {"decision": "dominant", "from": "V", "to": to},
                                  voice_from=original, original_lead=LEAD))
    return out


def main() -> None:
    made = variants()
    original = made[0]
    midi = render_midi_steps(BASE, OUT / "steps")
    master = BASE / "final" / f"{BASE.name}.flac"
    encode(master, OUT / "steps/sung.m4a")
    band, voice = OUT / original["stems"]["band"]["file"], OUT / original["stems"]["voice"]["file"]
    playable = {"key_and_chords": [midi["chords"]], "rhythm_picture": [midi["rhythm"]], "melody": [midi["melody"]],
                "band": [band], "voice": [voice], "sung_guide": [OUT / "steps/sung.m4a"]}
    stems = BASE / "final/stems"
    artefacts = {"idea_and_form": [], "key_and_chords": [LEAD, midi["chords"]], "rhythm_picture": [SQUARE, midi["rhythm"]],
                 "lyrics": [REWRITE / "umka_jazz_v5.ru.txt"], "melody": [midi["melody"]],
                 "band": [stems / f"{BASE.name}_piano.flac", stems / f"{BASE.name}_drums.flac"],
                 "voice": [stems / f"{BASE.name}_vocal.flac"], "sung_guide": [master]}
    meta = {"title": _label("The museum wakes", "Музей просыпается"), "language": "ru", "style": "jazz_standard",
            "key": "Em", "bpm": original["bpm"], "metre": original["metre"],
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                                     check=True).stdout.strip()}
    record = write_run(WORK, meta, [REWRITE / "steps", WORK / "steps"], artefacts)
    print(export_song("umka-jazz", made, page_steps(record, playable, OUT), OUT, ["original", "square"], run=record))


if __name__ == "__main__":
    main()
