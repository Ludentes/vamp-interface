"""Export a song of the lessons to `public/songs/<id>`: `original`, `square`, `dominant-iv`, `dominant-i`, `open-end`,
and the versions only lessons play (`LESSON_LABELS`, marked `lesson_only`).

    .venv-music/bin/python -m playground.pipeline.make_song                      # umka-jazz, sung in Russian
    .venv-music/bin/python -m playground.pipeline.make_song --song umka-jazz-en  # the same song sung in English

A song is described by `work/<id>/recipe.json`: its title ({en, ru}), language, key, style, voice settings, lead
sheets (as written, with the square rhythm, and with verses that do not end on home), lyrics file, and the sung builds
of those leads (`builds`, `base`, `square_base`, `open_base`), paths from the repo root. The builds are only read: their dry vocal and key are reused, and every band
is built here. The dominant variants keep the melody, so they keep the original's voice.
`lesson_builds` is the path prefix of the sung builds of the lesson versions; their leads are in `work/<id>/leads/`. The step texts a visitor reads
are `work/<id>/steps/`; the run record is `work/<id>/run.json`. A second song names the first in `same_form_as`: it
must keep its variants, bars, sections and chords, because the lessons' bar numbers serve both.

The last step, "The finished recording" (`work/<id>/final/`), appears once its audio is given:

    .venv-music/bin/python -m playground.pipeline.make_song --recording PATH

The path is kept in `work/<id>/recording.txt`, so later runs need no option.

After a change to step texts only, `--texts-only` rewrites `run.json` and `song.json` and leaves the audio alone.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from playground.pipeline.export import SHARED, ExportError, encode, export_song, export_variant, page_steps
from playground.pipeline.make_test_song import build_band
from playground.pipeline.render_steps import render_midi_steps
from playground.pipeline.run_record import parse_step, write_run
from playground.pipeline.variants import check_same_except, with_dominant, with_open_endings
from playground.pipeline.voice import spanned_base, spliced_base
from scripts.music_spec.lyrics import norm

REPO = Path(__file__).resolve().parents[2]
WORKS = REPO / "playground/pipeline/work"
SONGS = REPO / "playground/public/songs"
WORK, OUT = WORKS / "umka-jazz", SONGS / "umka-jazz"      # the first song, which the tests read
SAME_BAND = ("square", "open-end", "no-motif", "wrong-stress")      # only the voice differs: they play the original's band
TEXT_FIELDS = ("title", "chosen", "why", "sound", "alternatives")


@dataclass(frozen=True)
class Recipe:
    id: str
    work: Path
    out: Path
    title: dict[str, str]
    language: str
    key: str
    style: str
    voice_config: Path
    lead: Path
    square: Path
    open: Path
    lyrics: Path
    base: Path
    square_base: Path
    open_base: Path
    same_form_as: str | None
    lesson_builds: Path | None = None      # the sung builds of the lessons' versions: this path + the version's name


def load_recipe(song_id: str, works: Path = WORKS) -> Recipe:
    path = works / song_id / "recipe.json"
    if not path.is_file():
        raise SystemExit(f"make_song: no recipe for {song_id!r}: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    title = data.get("title") or {}
    if not all(str(title.get(lang) or "").strip() for lang in ("en", "ru")):
        raise SystemExit(f"make_song: {path}: the title is needed in both en and ru")
    try:
        return Recipe(id=song_id, work=works / song_id, out=SONGS / song_id, title=title, language=data["language"],
                      key=data["key"], style=data["style"],
                      **{k: REPO / data[k] for k in ("voice_config", "lead", "square", "open", "lyrics")},
                      base=REPO / data["builds"] / data["base"], square_base=REPO / data["builds"] / data["square_base"],
                      open_base=REPO / data["builds"] / data["open_base"],
                      same_form_as=data.get("same_form_as"),
                      lesson_builds=REPO / data["lesson_builds"] if "lesson_builds" in data else None)
    except KeyError as e:
        raise SystemExit(f"make_song: {path}: the recipe has no {e.args[0]!r}") from None


def check_same_form(first: dict, other: dict) -> None:
    """Refuse a second song that the first one's bar numbers would not fit."""
    def form(song):
        return {**{k: song[k] for k in SHARED},
                "variants": [(v["id"], [(c["onset_q"], c["symbol"]) for c in v["chords"]]) for v in song["variants"]]}

    a, b = form(first), form(other)
    differ = [k for k in a if a[k] != b[k]]
    if differ:
        raise ExportError(f"the two songs differ in {', '.join(differ)}")


def _label(en: str, ru: str) -> dict[str, str]:
    return {"en": en, "ru": ru}


def check_sung(sung: dict, written: dict, base: Path) -> None:
    """Refuse a voice that sings something else than the lead says: another version's words, notes or timing."""
    a, b = ([(round(v["onset_q"], 3), round(v["dur_q"], 3), v["pitch"], v["syllable"]) for v in s["vocal"]
             if v["kind"] != "breath"] for s in (sung, written))
    if a != b:
        at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        raise ExportError(f"the voice of {base} does not sing this lead: note {at + 1} is {a[at:at + 1]}, not {b[at:at + 1]}")


def built(recipe: Recipe, name: str, lead: Path, base: Path, feel: str | None = None) -> Path:
    """This song's own band for `lead` (today's composer), under the dry vocal of the sung build `base`."""
    build_dir = recipe.work / "builds" / name
    build_band(lead, build_dir, base, recipe.voice_config, feel)
    check_sung(*(json.loads((d / "logs/score.json").read_text(encoding="utf-8")) for d in (base, build_dir)), base)
    return build_dir


def respell(melody: list[dict], lyrics: str) -> None:
    """Give the sung syllables back the apostrophes the build drops: "youre" is read as "you’re"."""
    spelt = {}
    for line in lyrics.splitlines():
        if not line.startswith(("#", "[", "lang:")):
            for syllable in re.split(r"[\s-]+", line):
                if "'" in syllable:
                    spelt[norm(syllable)] = re.sub(r"[^\w’]", "", syllable.lower().replace("'", "’"))
    for note in melody:
        note["syllable"] = spelt.get(norm(note["syllable"]), note["syllable"])


def variants(recipe: Recipe) -> list[dict]:
    text = recipe.lead.read_text(encoding="utf-8")
    check_same_except(text, recipe.square.read_text(encoding="utf-8"), "rhythm")
    if recipe.open.read_text(encoding="utf-8") != with_open_endings(text):
        raise ExportError(f"{recipe.open} is not {recipe.lead} with open endings")
    drafts = recipe.work / "drafts"
    drafts.mkdir(parents=True, exist_ok=True)
    copies = {}
    for name, source in (("original", recipe.lead), ("square", recipe.square), ("open-end", recipe.open)):   # the build writes beside its draft
        copies[name] = recipe.work / "builds/drafts" / source.name   # git-ignored: they only repeat the sources
        copies[name].parent.mkdir(parents=True, exist_ok=True)
        copies[name].write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    original = export_variant(built(recipe, "original", copies["original"], recipe.base), recipe.lead, recipe.out,
                              "original", _label("As written", "Как написано"), {})
    square = export_variant(built(recipe, "square", copies["square"], recipe.square_base), recipe.square, recipe.out,
                            "square", _label("All stresses on beats", "Все ударения на долях"),
                            {"decision": "rhythm", "from": "off the beat", "to": "on the beat"},
                            original_lead=recipe.lead)
    out = [original, square]
    for to, name, label in (("IV", "dominant-iv", _label("No strong pull (subdominant)", "Без сильной тяги (субдоминанта)")),
                            ("I", "dominant-i", _label("Home comes early", "Домой раньше времени"))):
        lead = drafts / f"{recipe.lead.stem}_{name.replace('-', '_')}.lead"
        lead.write_text(with_dominant(text, to), encoding="utf-8")
        out.append(export_variant(built(recipe, name, lead, recipe.base), lead, recipe.out, name, label,
                                  {"decision": "dominant", "from": "V", "to": to},
                                  voice_from=original, original_lead=recipe.lead))
    # The voice is the original's, except in the phrases whose last note moved.
    sung = spliced_base(recipe.base, recipe.open_base, recipe.work / "builds/open_voice")
    out.append(export_variant(built(recipe, "open-end", copies["open-end"], sung), recipe.open, recipe.out, "open-end",
                              _label("Verses stop short of home", "Куплеты не доходят до дома"),
                              {"decision": "ending", "from": "the home note", "to": "the next note up"},
                              original_lead=recipe.lead))
    if recipe.lesson_builds:
        out += lesson_versions(recipe, original, sung)
    for variant in out:
        respell(variant["melody"], recipe.lyrics.read_text(encoding="utf-8"))
    return out


LESSON_LABELS = {
    "major": _label("The verses in a major key", "Куплеты в мажоре"),
    "half-close": _label("Verses stop on the dominant", "Куплеты останавливаются на доминанте"),
    "surprise": _label("Another chord in place of home", "Вместо тоники другой аккорд"),
    "straight": _label("Without swing", "Без свинга"),
    "no-motif": _label("New notes in every line", "В каждой строке новые ноты"),
    "same-middle": _label("The middle goes like the verse", "Середина звучит как куплет"),
    "wrong-stress": _label("Weak syllables on the beats", "На долях безударные слоги")}


def lesson_voices(recipe: Recipe) -> list[Path]:
    """The sung builds the lesson versions are made of."""
    names = ("major", "straight", "no_motif", "same_middle", "wrong_stress") if recipe.lesson_builds else ()
    return [Path(f"{recipe.lesson_builds}{name}") for name in names]


def lesson_versions(recipe: Recipe, original: dict, open_voice: Path) -> list[dict]:
    """The versions only lessons use (`lesson_leads.py` writes their leads), in the order of LESSON_LABELS."""
    middle = next((a["onset_q"], b["onset_q"]) for a, b in zip(original["sections"], original["sections"][1:]) if a["name"] == "b")

    def sung(version: str) -> Path:
        return Path(f"{recipe.lesson_builds}{version.replace('-', '_')}")

    voices = recipe.work / "builds"
    # A part that does not change keeps the performance: the ear would compare the singing, not the music.
    major = spanned_base(sung("major"), recipe.base, middle, sung("major"), voices / "major_voice")
    same = spanned_base(recipe.base, sung("same-middle"), middle, sung("same-middle"), voices / "same_middle_voice")
    plan = {"major": (major, {"decision": "mode", "from": "minor", "to": "major"}),
            "half-close": (open_voice, {"decision": "phrase end", "from": "home", "to": "the dominant"}),
            "surprise": (recipe.base, {"decision": "phrase end", "from": "home", "to": "the sixth chord"}),
            "straight": (sung("straight"), {"decision": "feel", "from": "swing", "to": "straight"}),
            "no-motif": (sung("no-motif"), {"decision": "motif", "from": "one figure", "to": "new notes"}),
            "same-middle": (same, {"decision": "form", "from": "a a b a", "to": "a a a a"}),
            "wrong-stress": (sung("wrong-stress"), {"decision": "word stress", "from": "on the beat", "to": "off the beat"})}

    def build_of(version: str) -> tuple[Path, Path]:
        source = recipe.work / "leads" / f"{version.replace('-', '_')}.lead"
        lead = voices / "drafts" / f"{recipe.lead.stem}_{source.name}"      # the build writes beside its draft
        lead.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        return source, built(recipe, version, lead, plan[version][0], "straight" if version == "straight" else None)

    with ThreadPoolExecutor(3) as pool:
        builds = dict(zip(plan, pool.map(build_of, plan)))
    return [export_variant(builds[version][1], builds[version][0], recipe.out, version, LESSON_LABELS[version], changes,
                           voice_from=original if version == "surprise" else None, original_lead=recipe.lead,
                           own_harmony=version in ("major", "same-middle"), lesson_only=True)
            for version, (_, changes) in plan.items()]


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def refresh_texts(recipe: Recipe) -> None:
    """The step texts of the step files, put into the run record and song.json. No audio is read or written."""
    found = {md.stem.split("_", 1)[1]: parse_step(md.read_text(encoding="utf-8"))
             for folder in ("steps", "final") for md in (recipe.work / folder).glob("*.md")}
    run_path, song_path = recipe.work / "run.json", recipe.out / "song.json"
    run, song = (json.loads(p.read_text(encoding="utf-8")) for p in (run_path, song_path))
    run["song"] |= {"title": recipe.title, "language": recipe.language}
    for step in [*run["steps"], *song["steps"]]:
        if step["id"] in found:
            step |= {k: found[step["id"]][k] for k in TEXT_FIELDS}
    for variant in song["variants"]:
        respell(variant["melody"], recipe.lyrics.read_text(encoding="utf-8"))
    head = {"id": song["id"], "title": recipe.title, "language": recipe.language}
    _write(run_path, run)
    _write(song_path, head | {k: v for k, v in song.items() if k not in head})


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
    parser = argparse.ArgumentParser(description="export a song of the lessons")
    parser.add_argument("--song", default="umka-jazz", help="its folder under work/")
    parser.add_argument("--recording", help="audio of the finished recording: adds the last step")
    parser.add_argument("--texts-only", action="store_true", help="put the step texts in again; no audio is touched")
    args = parser.parse_args(argv)
    recipe = load_recipe(args.song)
    if args.texts_only:
        refresh_texts(recipe)
        return
    try:
        take = recording(args.recording, recipe.work)
        for build_dir in (recipe.base, recipe.square_base, recipe.open_base, *lesson_voices(recipe)):
            if not (build_dir / "audio/vocal_dry.wav").is_file():
                raise FileNotFoundError(f"no sung build at {build_dir}")
    except FileNotFoundError as e:
        raise SystemExit(f"make_song: {e}\nThe export needs the sung builds and the finished recording. They are not in "
                         "git: they are only on the computer where the song was made.") from None
    made = variants(recipe)
    original = made[0]
    if recipe.same_form_as:
        first = json.loads((SONGS / recipe.same_form_as / "song.json").read_text(encoding="utf-8"))
        check_same_form(first, {**{k: original[k] for k in SHARED}, "variants": made})
    own = recipe.work / "builds/original"
    midi = render_midi_steps(own, recipe.out / "steps")
    master = own / "final" / f"{recipe.lead.stem}.flac"   # the build names its files after the draft
    encode(master, recipe.out / "steps/sung.m4a")
    band, voice = (recipe.out / original["stems"][part]["file"] for part in ("band", "voice"))
    playable = {"key_and_chords": [midi["chords"]], "rhythm_picture": [midi["rhythm"]], "melody": [midi["melody"]],
                "band": [band], "voice": [voice], "sung_guide": [recipe.out / "steps/sung.m4a"]}
    stems = own / "final/stems"
    artefacts = {"idea_and_form": [], "key_and_chords": [recipe.lead, midi["chords"]],
                 "rhythm_picture": [recipe.square, midi["rhythm"]], "lyrics": [recipe.lyrics], "melody": [midi["melody"]],
                 "band": [stems / f"{recipe.lead.stem}_piano.flac", stems / f"{recipe.lead.stem}_drums.flac"],
                 "voice": [stems / f"{recipe.lead.stem}_vocal.flac"], "sung_guide": [master]}
    meta = {"title": recipe.title, "language": recipe.language, "style": recipe.style,
            "key": recipe.key, "bpm": original["bpm"], "metre": original["metre"],
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                                     check=True).stdout.strip()}
    folders = [recipe.work / "steps"]
    if take:
        encode(take, recipe.out / "steps/recording.m4a")
        playable["recording"] = [recipe.out / "steps/recording.m4a"]
        artefacts["recording"] = [take]
        folders.append(recipe.work / "final")
    record = write_run(recipe.work, meta, folders, artefacts)
    print(export_song(recipe.id, made, page_steps(record, playable, recipe.out), recipe.out, ["original", *(v["id"] for v in made if v["id"] in SAME_BAND)],
                      run=record))


if __name__ == "__main__":
    main()
