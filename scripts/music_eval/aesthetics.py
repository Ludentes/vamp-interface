"""Learned whole-song quality scores, each run in its own environment as a subprocess, cached by audio sha256.

  songeval  - SongEval (2025; MuQ features + heads; 1-5 Coherence, Musicality, Memorability, Clarity, Naturalness),
              local clone /home/newub/w/SongEval run with the ComfyUI venv's python (it has muq). CC BY-NC-SA:
              research only.
  audiobox  - Meta Audiobox Aesthetics (2025; 1-10 PQ production quality, PC production complexity, CE content
              enjoyment, CU content usefulness), `audiobox_aesthetics` from PyPI in a throwaway uv env.
Both are optional: a failure is recorded in the result, not raised.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

from .audio import REPO, cache_dir, sha256

SONGEVAL_DIR = Path("/home/newub/w/SongEval")
_TORCH = ["--with", "torch==2.9.*", "--with", "torchaudio==2.9.*", "--with", "soundfile==0.13.*"]
# SongEval's requirements (librosa 0.11, muq 0.1.0, hydra-core 1.3.2; torch 2.7 relaxed to our 2.9). Not run with -I:
# eval.py imports model.py from its own folder (a local clone of the upstream repo).
SONGEVAL_CMD = ["uv", "run", "--isolated", "--no-project", "--python", "3.12", "--with", "muq==0.1.0", "--with", "hydra-core==1.3.2",
                "--with", "librosa==0.11.*", "--with", "safetensors", "--with", "transformers==4.46.*", *_TORCH, "python"]
AUDIOBOX_CMD = ["uv", "run", "--isolated", "--no-project", "--python", "3.12", "--with", "audiobox_aesthetics==0.0.4", "--with", "requests", *_TORCH,
                "python", "-I"]


def _child_env() -> dict:
    """The nested `uv run` must not see the harness's own venv (review finding 9)."""
    env = dict(os.environ)
    for k in ("VIRTUAL_ENV", "PYTHONPATH", "UV_PROJECT_ENVIRONMENT"):
        env.pop(k, None)
    return env


def _cache(kind: str) -> Path:
    p = cache_dir() / f"{kind}.json"
    return p


def _load(kind: str) -> dict:
    p = _cache(kind)
    return json.loads(p.read_text()) if p.exists() else {}


def _save(kind: str, d: dict) -> None:
    _cache(kind).write_text(json.dumps(d, indent=1))


def _as_wavs(paths: list[str], td: Path) -> dict[str, str]:
    """Write each file as <sha>.wav (SongEval keys results by file stem and reads only wav/mp3)."""
    import soundfile as sf
    out = {}
    for p in paths:
        h = sha256(p)
        dst = td / f"{h}.wav"
        if not dst.exists():
            y, sr = sf.read(p, always_2d=True)
            sf.write(dst, y, sr)
        out[h] = str(dst)
    return out


def songeval(paths: list[str]) -> dict[str, dict]:
    cache = _load("songeval")
    todo = [p for p in paths if sha256(p) not in cache]
    if todo:
        with tempfile.TemporaryDirectory(dir=cache_dir()) as td:
            td = Path(td)
            wavs = _as_wavs(todo, td)
            lst = td / "list.txt"
            lst.write_text("\n".join(wavs.values()) + "\n")
            r = subprocess.run(SONGEVAL_CMD + ["eval.py", "-i", str(lst), "-o", str(td / "out")],
                               cwd=SONGEVAL_DIR, capture_output=True, text=True, env=_child_env())
            res = td / "out" / "result.json"
            if res.exists():
                for h, v in json.loads(res.read_text()).items():
                    v["mean"] = round(sum(v.values()) / len(v), 4)
                    cache[h] = v
                _save("songeval", cache)
            else:   # keep cached scores of the other files (review finding 13)
                err = {"error": (r.stderr or "")[-400:]}
                return {p: cache.get(sha256(p), err) for p in paths}
    return {p: cache.get(sha256(p), {"error": "missing"}) for p in paths}


_AB_SCRIPT = r"""
import json, sys
import soundfile as sf
import torch
from audiobox_aesthetics.infer import initialize_predictor
pred = initialize_predictor()
paths = json.load(open(sys.argv[1]))
out = []
for p in paths:   # tensors, not paths: torchaudio 2.9 file loading needs torchcodec, which lacks FFmpeg 8 support
    y, sr = sf.read(p, always_2d=True, dtype="float32")
    out += pred.forward([{"path": torch.from_numpy(y.T.copy()), "sample_rate": sr}])
json.dump(out, open(sys.argv[2], "w"))
"""


def audiobox(paths: list[str]) -> dict[str, dict]:
    cache = _load("audiobox")
    todo = [p for p in paths if sha256(p) not in cache]
    if todo:
        with tempfile.TemporaryDirectory(dir=cache_dir()) as td:
            td = Path(td)
            wavs = _as_wavs(todo, td)
            (td / "in.json").write_text(json.dumps(list(wavs.values())))
            (td / "run_ab.py").write_text(_AB_SCRIPT)
            r = subprocess.run(AUDIOBOX_CMD + [str(td / "run_ab.py"), str(td / "in.json"), str(td / "out.json")],
                               cwd=td, capture_output=True, text=True, env=_child_env())
            if (td / "out.json").exists():
                for h, v in zip(wavs.keys(), json.loads((td / "out.json").read_text())):
                    cache[h] = {k: round(float(x), 3) for k, x in v.items()}
                _save("audiobox", cache)
            else:   # keep cached scores of the other files (review finding 13)
                err = {"error": (r.stderr or "")[-400:]}
                return {p: cache.get(sha256(p), err) for p in paths}
    return {p: cache.get(sha256(p), {"error": "missing"}) for p in paths}


def aas_lookup(audio: str) -> dict | None:
    """AAS lyric-coverage JSON written at generation time (exp_output/ace_aas/aas/<tag>.json), if any."""
    stem = Path(audio).stem.replace("_00001", "")
    p = REPO / "exp_output/ace_aas/aas" / f"{stem}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return {k: d.get(k) for k in ("dit_score", "lm_score", "line_coverage_mean")}
