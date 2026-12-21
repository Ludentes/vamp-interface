"""Whisper (faster-whisper medium, CPU int8) transcript + char error vs target for each probe clip,
plus simple acoustic descriptors (median f0 via autocorrelation is skipped; spectral centroid and HNR-proxy).
Usage: python -I asr_probe.py <wav_dir> > asr.txt"""
import sys, pathlib, json, numpy as np, soundfile as sf
from faster_whisper import WhisperModel
TARGET = "мама мыла раму"
def cer(a, b):
    a = "".join(c for c in a.lower() if c.isalpha() or c == " ").strip(); b = b.lower()
    d = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[len(b)] / len(b), a
m = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=2)
d = pathlib.Path(sys.argv[1])
meta = {json.loads(l)["clip"]: json.loads(l)["desc"] for l in open(d / "renders.jsonl")}
for w in sorted(d.glob("*.wav")):
    x, sr = sf.read(w)
    S = np.abs(np.fft.rfft(x[: len(x) // 2048 * 2048].reshape(-1, 2048) * np.hanning(2048), axis=1))
    f = np.fft.rfftfreq(2048, 1 / sr); cen = float(np.median((S * f).sum(1) / (S.sum(1) + 1e-9)))
    segs, _ = m.transcribe(str(w), language="ru", beam_size=5, vad_filter=False)
    txt = " ".join(s.text for s in segs).strip(); e, norm = cer(txt, TARGET)
    print(json.dumps({"clip": w.stem, "desc": meta.get(w.stem), "asr": txt, "cer": round(e, 3), "centroid_hz": round(cen)}, ensure_ascii=False), flush=True)
