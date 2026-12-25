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

from playground.pipeline.variants import arrival_indices, arrival_pairs, lead_spec, run_start
from scripts.music_spec.harmony import analyse, name_pc
from scripts.music_spec.lyrics import norm
from scripts.music_spec.score_spec import gates
from scripts.music_spec.spec import Spec
from scripts.music_spec.styles import get_style
from scripts.music_symbolic.score import build_song

SHARED = ("bpm", "metre", "sections", "bars", "length_q")   # moved to the top of song.json
MAX_STEM_BYTES = 3_000_000                                   # per variant, design *When things go wrong*
RUB_MIN_Q = 1.0                                              # a shorter clash passes by


def _text(en: str, ru: str) -> dict[str, str]:
    return {"en": en, "ru": ru}


PULL_HOME, PULL = _text("pull home", "тянет домой"), _text("pull", "тянет")   # PULL: home is put off
PULL_ELSEWHERE = _text("pull elsewhere", "тянет в сторону")                  # another chord's dominant
PLAIN = {"T": _text("home", "дом"), "S": _text("away", "в пути"),   # "D" by where the chord goes: _chords
         "colour": _text("colour", "краска"), "passing": _text("passing", "проходящий"),
         "embellishing": _text("ornament", "вспомогательный")}
STOP = _text("stop", "остановка")   # the chord another chord's dominant pulls to: a rest on the way
GATES = {
    "G0_parse": _text("The song's files disagree about its key, metre or timing.",
                      "Файлы песни расходятся в тональности, размере или ритме."),
    "G1_lyrics": _text("The words do not fit the sung notes.", "Слова не ложатся на спетые ноты."),
    "G2_range": _text("The melody is too wide for one voice.", "Диапазон мелодии слишком велик для одного голоса."),
    "G3_key": _text("Too much of the melody is outside the key and the chords.",
                    "Слишком много нот не входит в тональность и аккорды."),
    "G4_chords": _text("Some sung bars have no chord under them.", "Под некоторыми спетыми тактами нет аккорда."),
    "G5_singable": _text("Part of the line is hard to sing: too fast, too big a jump, or no room to breathe.",
                         "Часть мелодии трудно спеть: слишком быстро, слишком большой скачок или негде вдохнуть."),
    "G6_pushes": _text("Too many stressed syllables come ahead of the beat.",
                       "Слишком много ударных слогов опережают долю."),
}
OTHER_GATE = _text("The composer's check of this version found a problem.",
                   "Проверка нот нашла в этом варианте проблему.")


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
    """The build's own stem, by the name of the draft it was built from: the folder may still hold an older song's."""
    draft = Path(json.loads((build_dir / "logs/score.json").read_text(encoding="utf-8"))["draft"]).stem
    path = build_dir / "final/stems" / f"{draft}_{part}.flac"
    return path if path.is_file() else None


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
    peak = float(np.abs(mix).max(initial=0.0))
    if peak > 1.0:
        raise ExportError(f"stem {sources[0].name} would clip: the sum of {len(sources)} stems peaks at {peak:.2f}")
    length = len(mix) / rate
    if length < need_s:
        raise ExportError(f"stem {sources[0].name} is cut short: {length:.2f} s for a {need_s:.2f} s song")
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "stem.wav"
        sf.write(wav, mix, rate, subtype="PCM_24")
        encode(wav, dst)
    return {"file": dst.name, "length_s": round(length, 3)}


def _rubs(spec: Spec) -> list[tuple[int, object, float]]:
    """(note index, chord, time) of every held sung note a semitone above a tone of the chord under it."""
    ends = [c.time for c in spec.chords[1:]] + [spec.end]
    out = []
    for i, note in enumerate(spec.notes):
        for chord, end in zip(spec.chords, ends):
            overlap = min(note.onset + note.dur, end) - max(note.onset, chord.time)
            pc = note.pitch % 12
            if overlap >= RUB_MIN_Q - 1e-6 and pc not in chord.pcs and (pc - 1) % 12 in chord.pcs:
                out.append((i, chord, max(note.onset, chord.time)))
    return out


def _gates(spec: Spec) -> set[str]:
    return {name for name, why in gates(spec).items() if why}


_SOLFEGE = dict(zip("CDEFGAB", ("до", "ре", "ми", "фа", "соль", "ля", "си")))


def _solfege(name: str) -> str:
    """A note's letter name as a Russian reader says it: F# -> фа-диез."""
    return _SOLFEGE[name[0]] + {"#": "-диез", "b": "-бемоль", "-": "-бемоль"}.get(name[1:2], "")


def _checks(built: Spec, original: Spec) -> list[dict]:
    """What the composer's gates and the rub rule say, on the built song (the page's key and bar numbers). `new`:
    the original does not have it."""
    had_gates = _gates(original)
    had_rubs = {(i, chord.symbol) for i, chord, _ in _rubs(original)}
    out = [GATES.get(name, OTHER_GATE) | {"new": name not in had_gates}
           for name in sorted(_gates(built))]
    for i, chord, at in _rubs(built):
        bar = next(k for k, (s, l, _) in enumerate(built.bars) if s - 1e-9 <= at < s + l - 1e-9) + 1
        name = re.sub(r"-?\d+$", "", built.key_at(at).spell(built.notes[i].pitch))
        out.append(_text(f"Bar {bar}: the sung {name} rubs against the chord {chord.symbol}.",
                         f"Такт {bar}: спетая нота {_solfege(name)} спорит с аккордом {chord.symbol}.")
                   | {"new": (i, chord.symbol) not in had_rubs})
    return out


def _arrival_marks(built: Spec, original: Spec) -> dict[int, dict]:
    """{chord index: {"role", "key", "roman"}} for each place the original arrives home: the preparing ii, the chord
    before home (whatever this variant puts there) and home, numbered in the home chord's key."""
    marks: dict[int, dict] = {}
    rank = {"approach": 2, "prepare": 1, "home": 0}
    readings_before = original.readings()
    for i, h in arrival_pairs(original):
        start = run_start(readings_before, i)          # a held dominant is several chords, all replaced together
        key = original.key_at(original.chords[h].time)
        root = name_pc(analyse([original.chords[h].symbol], key, get_style(original.style)).readings[0].root)
        places = [(j, "approach") for j in range(start, i + 1)] + [(h, "home")]
        if start > 0 and (built.chords[start - 1].root - root) % 12 == 2:
            places.insert(0, (start - 1, "prepare"))
        first = places[0][0]
        readings = analyse([c.symbol for c in built.chords[first:h + 1]], key, get_style(built.style)).readings
        for j, role in places:
            if j not in marks or rank[role] > rank[marks[j]["role"]]:
                marks[j] = {"role": role, "key": key.name, "roman": readings[j - first].figure}
    return marks


def _chords(built: Spec, original: Spec) -> list[dict]:
    """The variant's `chords[]`. A dominant pulls home when, in this variant, its run goes to the local tonic (in the
    key in force there). Otherwise the key's own dominant just pulls, and another chord's pulls elsewhere. A colour chord is
    a stop when such a dominant has just pulled to it, and away when it prepares a pull home (the ii of the key to come)."""
    readings = built.readings()
    home = {j for i in arrival_indices(built) for j in range(run_start(readings, i), i + 1)}
    marks = _arrival_marks(built, original)

    def plain(i: int, chord, r) -> dict[str, str]:
        if r.function == "D":
            return PULL_HOME if i in home else PULL_ELSEWHERE if "/" in r.figure else PULL
        if r.function == "colour":
            if marks.get(i, {}).get("role") == "prepare":
                return PLAIN["S"]
            if i and readings[i - 1].function == "D" and "/" in readings[i - 1].figure \
                    and (built.chords[i - 1].root - chord.root) % 12 == 7:
                return STOP
        if r.function == "T" and r.figure.lower().startswith("vi") \
                and not re.match(r"i(?![iv])", marks.get(i, {}).get("roman", ""), re.I):
            return PLAIN["S"]                      # a relative of home (vi, VI) is not home: the surprise ending rests on it
        return PLAIN[r.function]

    return [{"onset_q": c.time, "symbol": c.symbol, "roman": r.figure, "function": r.function,
             "plain": dict(plain(i, c, r))}
            | ({"arrival": marks[i]} if i in marks else {})
            for i, (c, r) in enumerate(zip(built.chords, readings))]


def _written(build_dir: Path, lead: Path, score: dict, original_lead: Path | None) -> dict:
    """{chords, melody, checks and the SHARED fields} of a build, checked against its lead."""
    form = score["form"]
    draft = lead_spec(Path(lead).read_text(encoding="utf-8"), Path(lead).stem)
    song = build_song(draft, transpose=form["transpose_semitones"], accomp_rule=form["accomp_rule"])
    built = song.spec
    if [(c.time, c.symbol) for c in built.chords] != [(t, s) for t, s in score["chords"]] \
            or abs(song.end_q - form["song_quarters"]) > 1e-6:
        raise ExportError(f"the lead {lead} does not match the build {build_dir}")

    original = built
    if original_lead is not None:
        base = lead_spec(Path(original_lead).read_text(encoding="utf-8"), Path(original_lead).stem)
        original = build_song(base, transpose=form["transpose_semitones"], accomp_rule=form["accomp_rule"]).spec
        if [c.time for c in original.chords] != [c.time for c in built.chords]:
            raise ExportError(f"the chords of {original_lead} do not sit where this variant's do")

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
    return {"chords": _chords(built, original), "melody": melody, "checks": _checks(built, original),
            "bpm": int(score["bpm"]), "metre": score["meter"][0][1], "sections": sections, "bars": form["bars"],
            "length_q": song.end_q}


def score_of(build_dir: Path, lead: Path) -> dict:
    """The score fields of a variant whose sound is not this build's: a recording made after it."""
    score = json.loads((Path(build_dir) / "logs/score.json").read_text(encoding="utf-8"))
    notes = _written(Path(build_dir), lead, score, None)
    del notes["checks"]
    return notes


def export_variant(build_dir: Path, lead: Path, out: Path, variant_id: str, label: dict[str, str], changes: dict,
                   voice_from: dict | None = None, original_lead: Path | None = None, own_harmony: bool = False,
                   lesson_only: bool = False) -> dict:
    """The variant object of the design's *Data the page reads*, its stems written into `out`. It also carries the
    SHARED fields, which export_song checks and lifts. `voice_from`: an exported variant whose voice stem this one
    reuses (the sung line must be the same; the build's own voice is then ignored). `original_lead`: the unchanged
    draft, required when `changes` is not empty; arrivals and "new" checks are judged against it. `own_harmony`: the
    variant has another key or other chord places, so its arrivals are its own and no check of it is "new". `lesson_only`:
    the song page leaves it out."""
    if changes and original_lead is None:
        raise ExportError(f"variant {variant_id!r} changes something: pass original_lead")
    build_dir, out = Path(build_dir), Path(out)
    score = json.loads((build_dir / "logs/score.json").read_text(encoding="utf-8"))
    notes = _written(build_dir, lead, score, None if own_harmony else original_lead)
    melody, checks = notes["melody"], notes.pop("checks")

    need_s = notes["length_q"] * 60.0 / notes["bpm"]
    out.mkdir(parents=True, exist_ok=True)
    band = [p for p in (_stem(build_dir, "piano"), _stem(build_dir, "drums")) if p]
    if not band or (score.get("drums") and len(band) < 2):
        raise ExportError(f"no band stem in {build_dir}, or only one of piano and drums")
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

    return {"id": variant_id, "label": label, "changes": changes, "stems": stems, "checks": checks,
            **({"lesson_only": True} if lesson_only else {}), **notes}


def _share_band(body: list[dict], share: list[str], out: Path) -> tuple[list[dict], set[str]]:
    """The first id's band stem given to the others named. -> (variants, files nobody points at any more). Nothing
    is deleted here: every refusal comes first."""
    by_id = {v["id"]: v for v in body}
    unknown = [i for i in share if i not in by_id]
    if unknown or not share:
        raise ExportError(f"cannot share a band: no variant {unknown}")
    source = by_id[share[0]]
    harmony = [(c["onset_q"], c["symbol"]) for c in source["chords"]]
    for i in share[1:]:
        if [(c["onset_q"], c["symbol"]) for c in by_id[i]["chords"]] != harmony:
            raise ExportError(f"variant {i!r} has other chords than {share[0]!r}: it cannot use its band")
    band = source["stems"]["band"]
    replaced = {by_id[i]["stems"]["band"]["file"] for i in share}
    body = [v | {"stems": v["stems"] | {"band": dict(band)}} if v["id"] in share else v for v in body]
    return body, replaced - {s["file"] for v in body for s in v["stems"].values()}


def _head(run: Path) -> dict:
    """What song.json takes from the run record: the title and, when it is named, the language sung."""
    song = json.loads(Path(run).read_text(encoding="utf-8"))["song"]
    title = song.get("title")
    if not isinstance(title, dict) or not all(str(title.get(lang) or "").strip() for lang in ("en", "ru")):
        raise ExportError(f"the run record {run} has no title in both en and ru: {title!r}")
    head = {"title": {"en": title["en"], "ru": title["ru"]}}
    return head | ({"language": song["language"]} if song.get("language") else {})


def export_song(song_id: str, variants: list[dict], steps: list[dict], out: Path,
                share_band: list[str] | None, *, run: Path) -> Path:
    """Write `out/song.json`. Refuses variants of unequal tempo or length: the player's sync depends on them.
    `share_band`: ids that play one band stem, the first one's. `run`: the song's run record, for its title and language."""
    out = Path(out)
    head = _head(run)
    if not variants:
        raise ExportError("a song needs at least one variant")
    first = variants[0]
    for v in variants[1:]:
        for key in SHARED:
            if v[key] != first[key]:
                raise ExportError(f"variant {v['id']!r} has {key} {v[key]!r}, {first['id']!r} has {first[key]!r}")
    body = [{k: v[k] for k in v if k not in SHARED} for v in variants]
    unused: set[str] = set()
    if share_band is not None:
        body, unused = _share_band(body, share_band, out)
    for v in body:
        paths = [out / s["file"] for s in v["stems"].values()]
        missing = [p.name for p in paths if not p.is_file()]
        if missing:
            raise ExportError(f"variant {v['id']!r}: stem files missing: {missing}")
        size = sum(p.stat().st_size for p in paths)
        if size >= MAX_STEM_BYTES:
            raise ExportError(f"variant {v['id']!r}: {size / 1e6:.1f} MB of stems, the limit is 3 MB")
    for name in unused:
        (out / name).unlink(missing_ok=True)
    song = {"id": song_id, **head, **{k: first[k] for k in SHARED}, "variants": body, "steps": steps}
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
    return [{k: s[k] for k in ("id", "title", "chosen", "why", "sound", "alternatives")}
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
