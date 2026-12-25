"""Export the test song `public/songs/test-jazz` (the old jazz): `original` and `dominant-iv`.

    .venv-music/bin/python -m playground.pipeline.make_test_song

The dominant variant keeps the melody, so it keeps the voice: only its band is built from the changed draft. The
singing engine is not run; the original's dry vocal is used to balance the new mix.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from playground.pipeline.export import encode, export_song, export_variant, page_steps
from playground.pipeline.render_steps import render_midi_steps
from playground.pipeline.run_record import write_run
from playground.pipeline.variants import with_dominant
from scripts.music_spec.compose import build

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "playground/pipeline/work/test-jazz"
OUT = REPO / "playground/public/songs/test-jazz"
BASE = REPO / "exp_output/fundamentals_acceptance/spike_gap_band/builds/jazz_ru_a1_tr5_pexp60fixvib"
LEAD = REPO / "data/song_spec/drafts/fundamentals/jazz_ru_a1.lead"
VOICE_CONFIG = REPO / "exp_output/fundamentals_acceptance/scripts/cfg_ru_pexp60fix.json"


def build_band(lead: Path, build_dir: Path, base: Path = BASE, voice_config: Path = VOICE_CONFIG,
               feel: str | None = None) -> None:
    """build.py for every stage the band needs: score..tempo, piano, mix; never `vocal`. `base`: the sung build of the
    unchanged song, whose key and dry vocal are reused."""
    abc, side = build(lead.read_text(encoding="utf-8"))
    draft = lead.with_suffix(".abc")
    draft.write_text(abc, encoding="utf-8")
    lead.with_suffix(".lyrics.json").write_text(json.dumps(side, ensure_ascii=False, indent=1), encoding="utf-8")
    transpose = json.loads((base / "logs/score.json").read_text())["form"]["transpose_semitones"]
    for first, last in (("score", "tempo"), ("piano", "piano"), ("mix", "mix")):
        if first == "mix":
            shutil.copyfile(base / "audio/vocal_dry.wav", build_dir / "audio/vocal_dry.wav")
        subprocess.run([sys.executable, "-m", "scripts.music_symbolic.build", str(draft), "--out", str(build_dir),
                        "--voice-config", str(voice_config), "--tempo", "flat", "--transpose", str(transpose),
                        "--from", first, "--to", last, *(["--feel", feel] if feel else [])], cwd=REPO, check=True)


def main() -> None:
    original_text = LEAD.read_text(encoding="utf-8")
    lead_iv = WORK / "drafts/jazz_ru_a1_dominant_iv.lead"
    lead_iv.write_text(with_dominant(original_text, "IV"), encoding="utf-8")
    build_iv = WORK / "builds/dominant-iv"
    build_band(lead_iv, build_iv)

    original = export_variant(BASE, LEAD, OUT, "original", {"en": "Dominant (V7)", "ru": "Доминанта (V7)"}, {})
    iv = export_variant(build_iv, lead_iv, OUT, "dominant-iv",
                        {"en": "Subdominant (IV)", "ru": "Субдоминанта (IV)"},
                        {"decision": "dominant", "from": "V", "to": "IV"}, voice_from=original,
                        original_lead=LEAD)

    midi = render_midi_steps(BASE, OUT / "steps")
    master = next((BASE / "final").glob("*.flac"))
    encode(master, OUT / "steps/sung.m4a")
    playable = {**{name: [path] for name, path in midi.items()},
                "band": [OUT / original["stems"]["band"]["file"]], "sung": [OUT / "steps/sung.m4a"]}
    meta = {"title": {"en": "Jazz test song", "ru": "Тестовая джазовая песня"}, "language": "ru", "style": "jazz_standard", "key": "Eb",
            "bpm": original["bpm"], "metre": original["metre"],
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                                     check=True).stdout.strip()}
    record = write_run(WORK, meta, WORK / "steps",
                       {"chords": [LEAD, midi["chords"]], "rhythm": [midi["rhythm"]], "melody": [midi["melody"]],
                        "band": sorted((BASE / "final/stems").glob("*_piano.flac"))
                        + sorted((BASE / "final/stems").glob("*_drums.flac")), "sung": [master]})
    print(export_song("test-jazz", [original, iv], page_steps(record, playable, OUT), OUT, None, run=record))


if __name__ == "__main__":
    main()
