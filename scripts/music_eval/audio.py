"""Audio side: loading, vocal separation (cached), vocal-activity segments.

Separation: Mel-Band RoFormer vocals model by Kimberley Jensen (`vocals_mel_band_roformer.ckpt`, the file in
/home/newub/w/ComfyUI/models/audio_separator, symlinked, never written) through python-audio-separator. The output
is the *wet* vocal (training target includes production reverb), which is what the room metric needs. Stems are
cached by the input's sha256 under $MUSIC_EVAL_CACHE (default exp_output/music_eval/cache/sep).
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SR = 44100
MODEL_SRC = Path("/home/newub/w/ComfyUI/models/audio_separator")
MODEL_NAME = "vocals_mel_band_roformer.ckpt"


def cache_dir() -> Path:
    d = Path(os.environ.get("MUSIC_EVAL_CACHE", REPO / "exp_output/music_eval/cache"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path: str | Path, sr: int = SR, mono: bool = True) -> np.ndarray:
    import librosa
    import soundfile as sf
    y, s = sf.read(str(path), always_2d=True, dtype="float32")
    y = y.mean(1) if mono else y.T
    if s != sr:
        y = librosa.resample(y, orig_sr=s, target_sr=sr, axis=-1)
    return y.astype(np.float32)


_SEP = None


def _separator(workdir: Path):
    global _SEP
    if _SEP is None:
        from audio_separator.separator import Separator
        mdir = cache_dir() / "models"
        mdir.mkdir(exist_ok=True)
        for f in (MODEL_NAME, MODEL_NAME.replace(".ckpt", ".yaml")):
            if not (mdir / f).exists():
                (mdir / f).symlink_to(MODEL_SRC / f)
        _SEP = Separator(model_file_dir=str(mdir), output_dir=str(workdir), output_format="FLAC",
                         sample_rate=SR, log_level=30)
        _SEP.load_model(model_filename=MODEL_NAME)
    _SEP.output_dir = str(workdir)
    if getattr(_SEP, "model_instance", None) is not None:
        _SEP.model_instance.output_dir = str(workdir)
    return _SEP


def pick_vocal(files: list[str]) -> str:
    """Outputs are named "<in>_(Vocals)_<model>.flac" / "<in>_(Instrumental)_<model>.flac". The model name itself
    contains "vocals", so match the stem tag only (a bug in v1 picked the instrumental)."""
    return next(f for f in files if "_(vocals)_" in Path(f).name.lower())


def separate(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(vocal, accompaniment) mono float32 at SR. Cached."""
    import soundfile as sf
    key = sha256(path)
    c = cache_dir() / "sep" / f"{key}.npz"
    if c.exists():
        z = np.load(c)
        return z["vocal"], z["accomp"]
    c.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir()) as td:
        td = Path(td)
        src = td / "in.wav"                          # audio-separator names outputs after the input stem
        x = load(path, SR, mono=False)
        sf.write(src, x.T, SR)
        files = _separator(td).separate(str(src))
        voc = pick_vocal(files)
        v = load(Path(voc) if Path(voc).is_absolute() else td / voc, SR, mono=True)
    mix = load(path, SR, mono=True)
    n = min(len(v), len(mix))
    v, a = v[:n], (mix[:n] - v[:n])
    np.savez_compressed(c, vocal=v, accomp=a.astype(np.float32))
    return v, a


def frame_db(y: np.ndarray, sr: int = SR, win_s: float = 0.04, hop_s: float = 0.01) -> np.ndarray:
    import librosa
    rms = librosa.feature.rms(y=y, frame_length=int(win_s * sr), hop_length=int(hop_s * sr), center=True)[0]
    return 20 * np.log10(rms + 1e-9)


def vocal_segments(vocal: np.ndarray, sr: int = SR, rel_db: float = -30.0, abs_db: float = -55.0,
                   merge_gap_s: float = 0.35, min_seg_s: float = 0.15, hop_s: float = 0.01) -> list[tuple[float, float]]:
    """Vocal-activity spans on the separated vocal: frames above max(p95 level + rel_db, abs_db), median-smoothed
    over 0.1 s, gaps < merge_gap_s merged, spans < min_seg_s dropped."""
    from scipy.ndimage import median_filter
    db = frame_db(vocal, sr, hop_s=hop_s)
    if not len(db):
        return []
    thr = max(np.percentile(db, 95) + rel_db, abs_db)
    act = median_filter((db > thr).astype(np.uint8), size=max(1, int(0.1 / hop_s))) > 0
    segs, start = [], None
    for i, a in enumerate(act):
        if a and start is None:
            start = i
        if not a and start is not None:
            segs.append([start * hop_s, i * hop_s]); start = None
    if start is not None:
        segs.append([start * hop_s, len(act) * hop_s])
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < merge_gap_s:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [(round(a, 3), round(b, 3)) for a, b in merged if b - a >= min_seg_s]


def asr_chunks(segs: list[tuple[float, float]], dur: float, max_len: float = 20.0, pad: float = 0.25,
               join_gap: float = 1.2) -> list[tuple[float, float]]:
    """Group vocal spans into ASR clips: spans closer than join_gap join, a clip never exceeds max_len (a longer
    span is split evenly). Clips do not overlap, so no word is transcribed twice."""
    groups: list[list[float]] = []
    for a, b in segs:
        if groups and a - groups[-1][1] < join_gap and b - groups[-1][0] <= max_len:
            groups[-1][1] = b
        else:
            groups.append([a, b])
    out = []
    for a, b in groups:
        k = int(np.ceil((b - a) / max_len))
        step = (b - a) / k
        for i in range(k):
            out.append((a + i * step, a + (i + 1) * step))
    res = []
    for i, (a, b) in enumerate(out):
        lo = max(0.0, a - pad) if i == 0 else max(a - pad, (out[i - 1][1] + a) / 2)
        hi = min(dur, b + pad) if i == len(out) - 1 else min(b + pad, (b + out[i + 1][0]) / 2)
        res.append((round(lo, 3), round(hi, 3)))
    return res
