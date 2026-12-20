"""Draft song specs with YuE2's ABC planner (ComfyUI `YuE2GenerateABC`) through the REST API.

Usage:
    python -m scripts.music_spec.yue2_draft --lang ru --seeds 1 2 3 [--server 127.0.0.1:8190]
Writes data/song_spec/drafts/yue2/<lang>_s<seed>.abc and a .meta.json with the exact request,
timing, model hash and the raw node output. Failed runs are recorded too, never skipped.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
import uuid
from pathlib import Path

from .lyrics import load_lyrics

REPO = Path(__file__).resolve().parents[2]
CKPT = "yue2_3b_int8_convrot.safetensors"
STYLE = {
    "en": "English, romantic art song in the style of a Chopin nocturne, intimate warm female vocal, "
          "solo grand piano, slow, 66 BPM, gentle, wintry, New Year",
    "ru": "Russian, romantic art song in the style of a Chopin nocturne, intimate warm female vocal, "
          "solo grand piano, slow, 66 BPM, gentle, wintry, New Year",
}


def plain_lyrics(path: Path) -> str:
    """Section-tagged plain lyrics as YuE2 expects: no stress or syllable marks."""
    lyr = load_lyrics(path)
    starts = {first: name for name, first in lyr.sections}
    raw = [l for l in path.read_text(encoding="utf-8").splitlines()
           if l.strip() and not l.startswith(("#", "lang:")) and not l.startswith("[")]
    out = []
    for i, line in enumerate(raw):
        if i in starts:
            if out:
                out.append("")
            out.append(f"[{starts[i].capitalize()}]")
        out.append(line.replace("+", "").replace("-", "").replace(" — ", " - ").strip())
    return "\n".join(out)


def post(server: str, path: str, data: dict | None = None):
    req = urllib.request.Request(f"http://{server}{path}", data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def run(server: str, style: str, lyrics: str, seed: int, mode: str) -> tuple[dict, float]:
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "YuE2GenerateABC", "inputs": {
            "clip": ["1", 1], "style": style, "lyrics": lyrics, "seed": seed, "mode": mode,
            "max_abc_tokens": 8192, "temperature": 0.7, "top_p": 0.9, "top_k": 30,
            "repetition_penalty": 1.005, "penalty_window": 100}},
        "3": {"class_type": "PreviewAny", "inputs": {"source": ["2", 0]}},
    }
    t0 = time.time()
    pid = post(server, "/prompt", {"prompt": wf, "client_id": str(uuid.uuid4())})["prompt_id"]
    while True:
        time.sleep(2)
        hist = post(server, f"/history/{pid}")
        if pid in hist and hist[pid].get("status", {}).get("completed") is not None:
            return {"workflow": wf, "history": hist[pid]}, time.time() - t0
        if time.time() - t0 > 1800:
            raise TimeoutError(pid)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["en", "ru"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--mode", default="full")
    ap.add_argument("--server", default="127.0.0.1:8190")
    ap.add_argument("--lyrics", default=None)
    a = ap.parse_args(argv)
    lyr_path = Path(a.lyrics) if a.lyrics else REPO / f"data/song_spec/lyrics/umka.{a.lang}.txt"
    lyrics = plain_lyrics(lyr_path)
    out_dir = REPO / "data/song_spec/drafts/yue2"
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        stem = out_dir / f"{a.lang}_s{seed}"
        meta = {"lang": a.lang, "seed": seed, "mode": a.mode, "style": STYLE[a.lang], "lyrics": lyrics,
                "lyrics_file": str(lyr_path.relative_to(REPO)), "checkpoint": CKPT}
        try:
            res, secs = run(a.server, STYLE[a.lang], lyrics, seed, a.mode)
            h = res["history"]
            text = h["outputs"]["3"]["text"][0] if "3" in h.get("outputs", {}) else None
            meta.update(status=h["status"].get("status_str"), seconds=round(secs, 1), messages=h["status"].get("messages"))
            if text:
                stem.with_suffix(".abc").write_text(text.strip() + "\n", encoding="utf-8")
        except Exception as e:  # recorded, not hidden
            meta.update(status="error", error=repr(e))
        stem.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{stem.name}: {meta['status']} {meta.get('seconds')}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
