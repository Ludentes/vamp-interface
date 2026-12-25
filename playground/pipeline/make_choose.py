"""Make the excerpts of the "Help us choose" page from playground/choose/questions.json:

  .venv-music/bin/python -m playground.pipeline.make_choose

Each excerpt is cut at the same seconds, brought to one loudness and named by a hash, so neither the page nor the file
name says what it is. The key goes to playground/choose/key.json (not in git), which only the report reads."""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyloudnorm
import soundfile as sf

from playground.pipeline.export import encode

ROOT = Path(__file__).resolve().parents[2]
CHOOSE = ROOT / "playground/choose"
OUT = ROOT / "playground/public/choose"
LOUDNESS = -20.0        # LUFS; low enough that no excerpt has to be limited, which would colour one side
PEAK = 0.95
FADE_S = 0.15


def decode(path: Path) -> tuple[np.ndarray, int]:
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "x.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), str(wav)], check=True)
        return sf.read(wav, always_2d=True)


def excerpt(source: Path, start: float, end: float, target: Path) -> None:
    rate = sf.info(source).samplerate
    x, _ = sf.read(source, start=round(start * rate), stop=round(end * rate), always_2d=True)
    if len(x) < round((end - start) * rate):
        raise ValueError(f"{source} ends before {end} s")
    n = round(FADE_S * rate)
    ramp = np.linspace(0, 1, n)[:, None]
    x[:n] *= ramp
    x[-n:] *= ramp[::-1]
    x = x * 10 ** ((LOUDNESS - pyloudnorm.Meter(rate).integrated_loudness(x)) / 20)
    if np.abs(x).max() > PEAK:
        raise ValueError(f"{source}: too loud a peak at {LOUDNESS} LUFS, lower LOUDNESS for all")
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "x.wav"
        sf.write(wav, x, rate, subtype="PCM_24")
        encode(wav, target)


def plan(questions: dict) -> tuple[dict, dict, dict]:
    """-> what the page reads, the key, and the excerpts to make as {name: (source, from, to)}"""
    jobs, key = {}, {}

    def name(source: str, start: float, end: float, **facts) -> str:
        stem = hashlib.sha256(f"{source}|{start}|{end}".encode()).hexdigest()[:12]
        jobs[stem] = (source, start, end)
        entry = key.setdefault(stem, {"source": source, "sides": {}})
        entry["sides"].update(facts.pop("sides", {}))
        entry.update(facts)
        return stem

    pairs = []
    for q in questions["pairs"]:
        takes = []
        for song in q["songs"]:
            for seed in song["seeds"]:
                # In the order of the hashes, which says nothing about the sides.
                x, y = sorted(name(path.format(seed=seed), song["from"], song["to"], sides={q["id"]: {"side": number, "label": side}}, song=song["song"], seed=seed)
                              for number, (path, side) in enumerate(zip(song["takes"], q["sides"], strict=True)))
                takes.append({"x": x, "y": y})
        pairs.append({"id": q["id"], "takes": takes})
    g = questions["genres"]
    takes = [name(g["take"].format(guide=guide, genre=genre, seed=seed), g["from"], g["to"], genre=genre, guide=label, seed=seed)
             for guide, label in g["guides"].items() for genre in g["choices"] for seed in g["seeds"]]
    return {"pairs": pairs, "genres": {"choices": g["choices"], "takes": sorted(takes)}}, key, jobs


def make(questions: dict, root: Path, out: Path, key_file: Path) -> int:
    index, key, jobs = plan(questions)
    missing = [source for source, _, _ in jobs.values() if not (root / source).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} takes are missing, first: {missing[0]}")
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda job: excerpt(root / job[1][0], job[1][1], job[1][2], out / f"{job[0]}.m4a"), jobs.items()))
    # The old key is kept: answers about excerpts that are no longer asked still need it.
    old = json.loads(key_file.read_text(encoding="utf-8")) if key_file.exists() else {}
    for stem, entry in key.items():
        before = old.pop(stem, {})          # last in the file, so that the newest labels win
        old[stem] = {**before, **entry, "sides": {**before.get("sides", {}), **entry["sides"]}}
    key_file.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "index.json").write_text(json.dumps(index), encoding="utf-8")
    for file in out.glob("*.m4a"):
        if file.stem not in jobs:
            file.unlink()
    return len(jobs)


if __name__ == "__main__":
    print(make(json.loads((CHOOSE / "questions.json").read_text(encoding="utf-8")), ROOT, OUT, CHOOSE / "key.json"), "excerpts in", OUT)
