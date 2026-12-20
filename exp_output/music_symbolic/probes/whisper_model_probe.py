"""Probe: does the Whisper model limit the measured WER? Re-transcribes a built song's dry vocal (or master) per
line with several faster-whisper models. Usage: python -m ... probe.py OUT_DIR DRAFT stem|master model [model...]"""
import json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.music_spec.spec import load_draft
from scripts.music_symbolic.score import build_song
from scripts.music_symbolic import qc, tempo
out, draft, which = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
song = build_song(load_draft(draft))
tl = json.loads((out / "logs/tempo.json").read_text())
f = tempo.q_to_sec_fn([tuple(x) for x in tl["tempo_map"]])
p = out / "final" / "stems" / f"{draft.stem}_vocal_dry.flac" if which == "stem" else out / "final" / f"{draft.stem}.flac"
y, sr = sf.read(str(p), always_2d=True)
ref = qc.lyric_lines(Path("data") / "song_spec" / "lyrics" / f"umka.{song.lang}.txt")
res = {}
for m in sys.argv[4:]:
    t0 = time.time(); model = qc.load_model(m)
    rows = qc.per_line(song, f, y.mean(1), sr, model, song.lang, ref)
    res[m] = {"summary": qc.summarise(rows), "s": round(time.time() - t0, 1), "hyp": [r["hyp"] for r in rows]}
    print(m, res[m]["summary"], res[m]["s"], flush=True)
(out / f"probe_whisper_{which}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
