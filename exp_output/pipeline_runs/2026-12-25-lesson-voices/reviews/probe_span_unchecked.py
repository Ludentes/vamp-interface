"""1) Do the real spliced voices sing what their score says? 2) Does spanned_base refuse when they do not? (repo root)"""
import json, sys, tempfile
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, ".")
from playground.pipeline.make_song import load_recipe, check_sung
from playground.pipeline.voice import spanned_base
key = lambda v: (round(v["onset_q"], 3), round(v["dur_q"], 3), v["pitch"], v["syllable"])
sung = lambda p: [key(v) for v in json.loads((Path(p) / "logs/score.json").read_text())["vocal"] if v["kind"] != "breath"]
for song in ("umka-jazz", "umka-jazz-en"):
    r = load_recipe(song)
    L = lambda n: Path(f"{r.lesson_builds}{n}")
    lo, hi = 72.0, 104.0
    for name, base, other, sings in (("major", L("major"), r.base, L("major")), ("same", r.base, L("same_middle"), L("same_middle"))):
        mixed = [n for n in sung(base) if not lo <= n[0] < hi] + [n for n in sung(other) if lo <= n[0] < hi]
        print(song, name, "real splice sings its score:", sorted(mixed) == sorted(sung(sings)))
with tempfile.TemporaryDirectory() as t:
    t = Path(t); sr = 1000
    def make(name, pitches):
        (t / name / "logs").mkdir(parents=True); (t / name / "audio").mkdir()
        vocal = [{"onset_q": q, "dur_q": 1.0, "pitch": p, "syllable": "la", "kind": "syllable"} for q, p in zip((0, 2, 4, 6), pitches)]
        (t / name / "logs/score.json").write_text(json.dumps({"bpm": 60, "form": {"transpose_semitones": 0}, "vocal": vocal}))
        y = np.zeros((8000, 1))
        for v in vocal: y[int(v["onset_q"] * sr):int((v["onset_q"] + 1) * sr)] = v["pitch"] / 200
        sf.write(t / name / "audio/vocal_dry.wav", y, sr); return t / name
    a, b, s = make("a", (60, 60, 60, 60)), make("b", (60, 70, 70, 60)), make("s", (60, 64, 64, 60))   # s: neither a nor b
    out = spanned_base(a, b, (2, 6), s, t / "out")
    check_sung(json.loads((out / "logs/score.json").read_text()), json.loads((s / "logs/score.json").read_text()), out)
    y = sf.read(out / "audio/vocal_dry.wav")[0]
    print("accepted; score says", [n[2] for n in sung(out)], "audio sings", [round(float(y[int(q * sr) + 500]) * 200) for q in (0, 2, 4, 6)])
