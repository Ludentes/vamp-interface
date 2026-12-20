"""ASR on vocal-activity clips of the separated vocal.

Backends (models load once per process):
  whisper - faster-whisper large-v3, beam 5, temperature 0, no previous-text conditioning, no VAD (the clips are
            already vocal); CUDA fp16, CPU int8 fallback. Word timestamps on.
  gigaam  - GigaAM v4_ctc (Russian, CTC: acoustic, weak language prior, so it does not invent fluent text).
A clip whose transcript trips the hallucination filter (subtitle credits, repetition loop, wrong script) is dropped
and counted.
"""
from __future__ import annotations

import ctypes
import glob
import os
import site
import tempfile

import numpy as np

from .textnorm import hallucinated, normalise

_M: dict = {}


def _preload_cuda_libs():
    """ctranslate2 looks for libcublas/libcudnn of CUDA 12 on the loader path; torch's pip wheels ship them under
    site-packages/nvidia/*/lib. Load them by absolute path so no LD_LIBRARY_PATH is needed."""
    for sp in site.getsitepackages():
        for pat in ("nvidia/cublas/lib/libcublas*.so*", "nvidia/cudnn/lib/libcudnn*.so*"):
            for f in sorted(glob.glob(os.path.join(sp, pat))):
                try:
                    ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def whisper_model(name: str = "large-v3"):
    if name not in _M:
        from faster_whisper import WhisperModel
        try:
            _preload_cuda_libs()
            m = WhisperModel(name, device="cuda", compute_type="float16")
            m.transcribe(np.zeros(16000, np.float32), language="en")   # fail here, not mid-song
            _M["whisper_device"] = "cuda"
        except Exception:  # noqa: BLE001
            m = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=8)
            _M["whisper_device"] = "cpu"
        _M[name] = m
    return _M[name]


def whisper_clip(clip16: np.ndarray, lang: str, name: str = "large-v3") -> list[tuple[str, float]]:
    segs, _ = whisper_model(name).transcribe(clip16, language=lang, beam_size=5, word_timestamps=True,
                                             condition_on_previous_text=False, vad_filter=False, temperature=0.0)
    out = []
    for s in segs:
        for w in (s.words or []):
            for t in normalise(w.word, lang):
                out.append((t, float(w.start)))
    return out


def gigaam_clip(clip16: np.ndarray, lang: str, name: str = "v4_ctc") -> list[tuple[str, float]]:
    import soundfile as sf
    if name not in _M:
        import gigaam
        import torch
        _M[name] = gigaam.load_model(name, device="cuda" if torch.cuda.is_available() else "cpu")
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        sf.write(f.name, clip16, 16000)
        r = _M[name].transcribe(f.name)
    if isinstance(r, dict):
        r = r.get("raw", r.get("e2e", next(iter(r.values()))))
    text = getattr(r, "text", r if isinstance(r, str) else str(r))
    words = normalise(text, lang)
    dur = len(clip16) / 16000
    return [(w, dur * i / max(len(words), 1)) for i, w in enumerate(words)]   # no word times: spread evenly


BACKENDS = {"whisper": whisper_clip, "gigaam": gigaam_clip}


def transcribe(vocal16: np.ndarray, chunks: list[tuple[float, float]], lang: str, backend: str,
               vocab: set[str] | None = None) -> dict:
    words, times, dropped, clips = [], [], [], []
    fn = BACKENDS[backend]
    for a, b in chunks:
        clip = vocal16[int(a * 16000):int(b * 16000)].astype(np.float32)
        if len(clip) < 1600:
            continue
        ws = fn(clip, lang)
        toks = [w for w, _ in ws]
        h = hallucinated(toks, lang, vocab)
        clips.append({"t": [a, b], "text": " ".join(toks), "dropped": h})
        if h:
            dropped.append(h)
            continue
        words += toks
        times += [a + t for _, t in ws]
    return {"backend": backend, "words": words, "times": times, "clips": clips,
            "clips_dropped": len(dropped), "clips_total": len(clips),
            "device": _M.get("whisper_device") if backend == "whisper" else None}
