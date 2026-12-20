"""Render song-spec drafts to sung audio with YuE2 (ComfyUI `YuE2GenerateMusic` with a fixed ABC plan).

Same graph as the official `audio_yue2_text2music` template with ABC planning replaced by the draft's
ABC: checkpoint -> YuE2GenerateMusic(abc) -> EmptyYuE2LatentAudio(seconds) -> KSampler(32 steps, cfg 1,
dpm_2, sgm_uniform) -> VAEDecodeAudio -> SaveAudio (flac).

Every draft gets the same style text (no tempo: the ABC carries Q:), seed and settings.

Drafts must be approved as demos first (listening_pack.py); --unapproved renders anyway, as an experiment.

Usage:
    python -m scripts.music_spec.yue2_render DRAFT.abc ... --tag POOL [--unapproved] [--seed 7] [--server 127.0.0.1:8190]
Writes exp_output/song_spec/render/<tag>_<draft>.flac (not in git) and a .meta.json (request, timing, history)
for every draft, refused ones included. Exit code 1 if any draft was refused or failed.
The lyrics sent are the song's lyric file; a draft with `repeat:` must have the repeat written out there too
(G1 already requires the draft's syllables to match that file).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import uuid
from pathlib import Path

from .listening_pack import draft_id, is_approved
from .yue2_draft import CKPT, REPO, plain_lyrics, post

STYLE = {
    "en": "English, romantic art song in the style of a Chopin nocturne, intimate warm female vocal, "
          "solo grand piano, gentle, wintry, New Year",
    "ru": "Russian, romantic art song in the style of a Chopin nocturne, intimate warm female vocal, "
          "solo grand piano, gentle, wintry, New Year",
}
class _Refused(Exception):
    pass


COMFY_OUTPUT = Path.home() / "w/ComfyUI/output"
OUT = REPO / "exp_output/song_spec/render"


def workflow(abc: str, lang: str, seed: int, prefix: str, max_duration: float) -> dict:
    lyrics = plain_lyrics(REPO / f"data/song_spec/lyrics/umka.{lang}.txt")
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "YuE2GenerateMusic", "inputs": {
            "clip": ["1", 1], "style": STYLE[lang], "lyrics": lyrics, "abc": abc, "seed": seed, "mode": "full",
            "max_duration": max_duration, "temperature": 1.0, "top_p": 0.95, "top_k": 100,
            "repetition_penalty": 1.2}},
        "3": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["2", 0]}},
        "4": {"class_type": "EmptyYuE2LatentAudio", "inputs": {"seconds": ["2", 1], "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0],
            "seed": seed, "steps": 32, "cfg": 1.0, "sampler_name": "dpm_2", "scheduler": "sgm_uniform",
            "denoise": 1.0}},
        "6": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveAudio", "inputs": {"audio": ["6", 0], "filename_prefix": prefix}},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("drafts", nargs="+")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--server", default="127.0.0.1:8190")
    ap.add_argument("--unapproved", action="store_true",
                    help="render drafts nobody approved as a demo (an experiment, recorded in the meta)")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    drafts = [Path(d).resolve() for d in a.drafts]
    names = [f"{a.tag}_{d.stem}" for d in drafts]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise SystemExit(f"two drafts would write the same output {sorted(dup)}: render them under different --tag")
    bad = 0
    for d, name in zip(drafts, names):
        t0 = time.time()
        meta = {"draft": draft_id(d), "tag": a.tag, "seed": a.seed}
        try:
            lang = d.stem.split("_")[0]
            if lang not in STYLE:
                raise ValueError(f"draft name must start with a language ({'/'.join(STYLE)})_: {d.name}")
            meta["demo_approved"] = approved = is_approved(d)
            if not approved and not a.unapproved:
                meta["status"] = "refused: not approved as a demo (run listening_pack, or pass --unapproved)"
                raise _Refused
            for stale in OUT.glob(f"{name}.*"):
                stale.unlink()  # never leave an older take next to a new meta
            meta["workflow"] = wf = workflow(d.read_text(encoding="utf-8"), lang, a.seed, f"song_spec/{name}", 240.0)
            pid = post(a.server, "/prompt", {"prompt": wf, "client_id": str(uuid.uuid4())})["prompt_id"]
            while True:
                time.sleep(3)
                hist = post(a.server, f"/history/{pid}")
                if pid in hist and hist[pid].get("status", {}).get("completed") is not None:
                    break
                if time.time() - t0 > 3600:
                    raise TimeoutError(pid)
            meta["history"] = hist[pid]
            if not hist[pid]["status"]["completed"]:
                raise RuntimeError(f"ComfyUI prompt failed: {hist[pid]['status'].get('status_str')}")
            files = [f for o in hist[pid]["outputs"].values() for f in o.get("audio", [])]
            for f in files:
                src = COMFY_OUTPUT / f.get("subfolder", "") / f["filename"]
                shutil.copy(src, OUT / f"{name}{src.suffix}")
            meta["status"] = "success" if files else "error: no audio output"
        except _Refused:
            pass
        except Exception as e:  # recorded, never skipped
            meta["status"] = f"error: {e!r}"
        bad += meta["status"] != "success"
        meta["seconds"] = round(time.time() - t0, 1)
        suffix = ".refused.json" if meta["status"].startswith("refused") else ".meta.json"  # keeps an older take's meta
        (OUT / f"{name}{suffix}").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{meta['draft']} -> {name}: {meta['status']} {meta['seconds']}s", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
