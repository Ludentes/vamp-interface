"""Score variant renders with GigaAM-v4 (CTC: acoustic, little LM prior) and Whisper large-v3 (faster-whisper,
GPU), per score-aligned line clip, plus the consonant scores of diction_metrics.py.

    /home/newub/w/gigaam/.venv2/bin/python -I asr_score.py --asr gigaam   (Whisper: uvrun.sh python -I asr_score.py --asr whisper) RUN_DIR [RUN_DIR ...] [--audio FILE --clips JSON]
        [--asr gigaam,whisper] [--force]

RUN_DIR holds variant.json (clips, lang, wav). Writes RUN_DIR/asr_<asrs>[_<tag>].json (--wav scores another file, e.g. a master). Models are loaded once per process.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diction_metrics as dm  # noqa: E402

_MODELS: dict = {}


def load_audio16k(path: str) -> np.ndarray:
    import librosa
    import soundfile as sf
    y, sr = sf.read(path, always_2d=True, dtype="float32")
    y = y.mean(1)
    return librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y


def gigaam_model(name: str):
    if name not in _MODELS:
        import gigaam
        _MODELS[name] = gigaam.load_model(name, device="cuda")
    return _MODELS[name]


def gigaam_transcribe(model_name: str, clip: np.ndarray, lang: str) -> str:
    import tempfile

    import soundfile as sf
    m = gigaam_model(model_name)
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        sf.write(f.name, clip, 16000)
        r = m.transcribe(f.name)
    if isinstance(r, dict):
        r = r.get("raw", r.get("e2e", next(iter(r.values()))))
    return getattr(r, "text", r if isinstance(r, str) else str(r))


def whisper_transcribe(clip: np.ndarray, lang: str) -> str:
    if "whisper" not in _MODELS:
        from faster_whisper import WhisperModel
        _MODELS["whisper"] = WhisperModel("large-v3", device="cuda", compute_type="float16")
    segs, _ = _MODELS["whisper"].transcribe(clip, language=lang, beam_size=5, condition_on_previous_text=False,
                                            vad_filter=False, temperature=0.0)
    return " ".join(s.text for s in segs)


ASRS = {"gigaam": lambda c, l: gigaam_transcribe("v4_ctc", c, l),
        "gigaam_rnnt": lambda c, l: gigaam_transcribe("v4_rnnt", c, l),
        "whisper": whisper_transcribe}


def score(wav: str, clips: list[dict], lang: str, asrs: list[str]) -> dict:
    y = load_audio16k(wav)
    out = {}
    for asr in asrs:
        rows = []
        for c in clips:
            seg = y[int(c["s0"] * 16000):int(c["s1"] * 16000)]
            hyp = ASRS[asr](seg, lang)
            row = dm.score_line(lang, c["ref"], hyp)
            row["line"] = c["line"]
            rows.append(row)
        out[asr] = {"summary": dm.summarise(lang, rows), "lines": rows}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--asr", default="gigaam,whisper")
    ap.add_argument("--wav", default=None, help="score this file instead of the run's vocal_dry.wav")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    asrs = a.asr.split(",")
    for run in a.runs:
        run = Path(run)
        if not (run / "variant.json").exists():
            continue
        meta = json.loads((run / "variant.json").read_text())
        dst = run / (f"asr_{a.asr.replace(',', '+')}{'_' + a.tag if a.tag else ''}.json")
        if dst.exists() and not a.force:
            print("skip", run)
            continue
        wav = a.wav or meta["wav"]
        res = score(wav, meta["clips"], meta["lang"], asrs)
        res["wav"] = wav
        dst.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(run.parent.name, run.name, {k: v["summary"] for k, v in res.items() if isinstance(v, dict)}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
