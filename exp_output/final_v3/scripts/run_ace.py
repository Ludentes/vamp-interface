"""final_v3 ACE-Step 1.5 driver: plain text2music (baseline) and cover from our guide (AceStepCoverControl node).

Settings as exp_output/ace_aas/scripts/run_generation.py (plain) and exp_output/ace_cover/scripts/run_cover.py
(cover): turbo AIO checkpoint, shift 3, 8 euler steps, cfg 1.0, LM cfg 2.0 / T 0.85 / top_p 0.9; same seed for the LM
and the sampler. Plain: LM on, bpm 66, length from ace_common.duration_rule, AAS node (dit_score / recall) on.
Cover: LM off (the guide is the plan), bpm / key / length from the guide JSON (render_guides.py), AAS node on.

Usage:
  python run_ace.py plain --song v3_en --caption capA_dry --seeds 101-116 [--keyscale "C major"] [--lyric-mode plain]
  python run_ace.py cover --song v3_en --guide GUIDE.json --strength 0.7 [--timbre-ref REF.flac] --seeds 1-4
Takes: audio/<mode>/<tag>_00001.flac; per-take JSON (settings + workflow) takes/<tag>.json; AAS JSON aas/<tag>.json
(git-ignored); log logs/runs.jsonl. A take whose JSON exists is skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ace_common as C  # noqa: E402

COMFY = Path("/home/newub/w/ComfyUI")
STEPS, SHIFT = 8, 3.0


def stage_input(src: Path) -> str:
    h = hashlib.sha1(str(Path(src).resolve()).encode()).hexdigest()[:8]
    dst = COMFY / "input/final_v3" / f"{Path(src).stem}_{h}{Path(src).suffix}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_mtime < Path(src).stat().st_mtime:
        shutil.copy2(src, dst)
    return f"final_v3/{dst.name}"


def encoder(a, seed, lyr, bpm, seconds, keyscale, codes: bool, meter=None, timesignature="4") -> dict:
    """meter/timesignature: the guide meta's "meter" and "ace_timesignature" (scripts/music_symbolic/guide.py); a
    plain render or an older guide sends 4 and the caption unchanged."""
    return {"class_type": "TextEncodeAceStepAudio1.5", "inputs": {
        "clip": ["1", 1], "tags": C.caption(a.caption, bpm, meter), "lyrics": lyr, "seed": seed, "bpm": bpm,
        "duration": seconds, "timesignature": timesignature, "language": C.SONGS[a.song]["lang"], "keyscale": keyscale,
        "generate_audio_codes": codes, "cfg_scale": 2.0, "temperature": 0.85, "top_p": 0.9, "top_k": 0, "min_p": 0.0}}


def timbre_label(ref) -> str:
    """Full stem (minus ComfyUI's _00001) + a hash of the resolved path, as run_cover.py did: two refs that share a
    long prefix (plain takes of one cell) must not collide (review finding 1, probe p2)."""
    if not ref:
        return "none"
    h = hashlib.sha1(str(Path(ref).resolve()).encode()).hexdigest()[:6]
    return f"{Path(ref).stem.replace('_00001', '')}-{h}"


def guide_path(guide_json, p) -> Path:
    """Paths in a guide JSON are absolute (render_guides.py); a relative one is read against the JSON's folder."""
    p = Path(p)
    return p if p.is_absolute() else Path(guide_json).resolve().parent / p


def make_tag(a, seed) -> str:
    t = f"{a.song}_{a.mode}_{a.caption}"
    if a.lyric_mode != "plain":
        t += f"_l-{a.lyric_mode}"
    if a.mode == "plain":
        t += f"_d{a.seconds_resolved:g}" + (f"_k{a.keyscale.replace(' ', '')}" if a.keyscale_given else "")
    else:
        g = json.loads(Path(a.guide).read_text())
        t += f"_g-{g['name']}_cs{a.strength:.2f}_t-{timbre_label(a.timbre_ref)}"
    return f"{t}{a.suffix}_s{seed}"


def workflow(a, seed: int, tag: str):
    lyr = C.ace_lyrics_text(a.song, a.lyric_mode)
    wf = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ace_step_1.5_turbo_aio.safetensors"}},
          "3": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["2", 0]}},
          "5": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": SHIFT}},
          "7": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
          "8": {"class_type": "SaveAudio", "inputs": {"audio": ["7", 0], "filename_prefix": f"{a.mode}/{tag}"}}}
    meta = {"tag": tag, "song": a.song, "mode": a.mode, "caption": a.caption, "caption_text": None, "seed": seed,
            "lyric_mode": a.lyric_mode, "lyrics_file": C.SONGS[a.song]["lyrics"]}
    model = ["5", 0]
    if a.mode == "plain":
        bpm, seconds, keyscale = 66, a.seconds_resolved, a.keyscale
        wf["2"] = encoder(a, seed, lyr, bpm, seconds, keyscale, True)
        score_midi = None
    else:
        g = json.loads(Path(a.guide).read_text())
        bpm, seconds, keyscale = g["bpm"], round(g["seconds"], 2), g["keyscale"]
        wf["2"] = encoder(a, seed, lyr, bpm, seconds, keyscale, False, g.get("meter"), g.get("ace_timesignature", "4"))
        wf["10"] = {"class_type": "LoadAudio", "inputs": {"audio": stage_input(guide_path(a.guide, g["audio"]))}}
        wf["11"] = {"class_type": "VAEEncodeAudio", "inputs": {"audio": ["10", 0], "vae": ["1", 2]}}
        inp = {"model": ["5", 0], "guide": ["11", 0], "cover_strength": a.strength,
               "timbre_mode": "reference" if a.timbre_ref else "none", "timbre_crop": "3x10s"}
        if a.timbre_ref:
            wf["13"] = {"class_type": "LoadAudio", "inputs": {"audio": stage_input(Path(a.timbre_ref))}}
            wf["14"] = {"class_type": "VAEEncodeAudio", "inputs": {"audio": ["13", 0], "vae": ["1", 2]}}
            inp["timbre"] = ["14", 0]
        wf["20"] = {"class_type": "AceStepCoverControl", "inputs": inp}
        model = ["20", 0]
        score_midi = str(guide_path(a.guide, g["score_midi"]))
        meta.update({"guide": a.guide, "guide_audio": g["audio"], "strength": a.strength, "timbre_ref": a.timbre_ref})
    wf["4"] = {"class_type": "EmptyAceStep1.5LatentAudio", "inputs": {"seconds": seconds, "batch_size": 1}}
    wf["6"] = {"class_type": "KSampler", "inputs": {
        "model": model, "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0], "seed": seed,
        "steps": STEPS, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}}
    if not a.no_aas:
        wf["9"] = {"class_type": "AceStepLyricCoverage", "inputs": {
            "model": ["5", 0], "clip": ["1", 1], "positive": ["2", 0], "latent": ["6", 0], "lyrics": lyr,
            "language": C.SONGS[a.song]["lang"], "inference_steps": 8, "noise_seed": 42,
            "save_path": str(C.ARCH / "aas" / f"{tag}.json")}}
    meta.update({"caption_text": wf["2"]["inputs"]["tags"], "bpm": bpm, "seconds": seconds, "keyscale": keyscale,
                 "score_midi": score_midi, "lyrics": lyr})
    return wf, meta


def post(server, path, data=None):
    req = urllib.request.Request(f"http://{server}{path}", data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def run_one(server, wf):
    try:
        pid = post(server, "/prompt", {"prompt": wf})["prompt_id"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"/prompt rejected: {e.read().decode(errors='replace')[:3000]}") from e
    t0 = time.time()
    while True:
        time.sleep(1.0)
        h = post(server, f"/history/{pid}")
        if pid in h:
            return h[pid], time.time() - t0
        if time.time() - t0 > 1800:
            raise TimeoutError(pid)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plain", "cover"])
    ap.add_argument("--server", default="127.0.0.1:8199")
    ap.add_argument("--song", choices=list(C.SONGS), required=True)
    ap.add_argument("--caption", choices=list(C.CAPTIONS), default="dry")
    ap.add_argument("--lyric-mode", choices=list(C.ace_lyrics.MODES), default="plain")
    ap.add_argument("--seeds", default="1-4")
    ap.add_argument("--seconds", default="auto", help="plain: seconds or 'auto' (ace_common.duration_rule)")
    ap.add_argument("--keyscale", default=None, help="plain: ACE keyscale (default Eb major, the earlier runs')")
    ap.add_argument("--guide", default=None, help="cover: guide JSON written by render_guides.py")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--timbre-ref", default=None)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--no-aas", action="store_true")
    a = ap.parse_args(argv)
    if a.mode == "cover" and not a.guide:
        ap.error("cover needs --guide")
    if not 0.0 <= a.strength <= 1.0:
        ap.error("strength in [0, 1]")
    a.keyscale_given = a.keyscale is not None
    a.keyscale = a.keyscale or "Eb major"
    a.seconds_resolved = (C.duration_rule(C.REPO / C.SONGS[a.song]["lyrics"]) if a.seconds == "auto"
                          else float(a.seconds))
    for d in ("takes", "logs", "aas"):
        (C.ARCH / d).mkdir(exist_ok=True)
    lo, hi = (int(x) for x in a.seeds.split("-"))
    for seed in range(lo, hi + 1):
        tag = make_tag(a, seed)
        if (C.ARCH / "takes" / f"{tag}.json").exists():
            print("skip", tag)
            continue
        wf, meta = workflow(a, seed, tag)
        for attempt in range(3):  # the GPU is shared: retry an OOM'd sampler
            hist, wall = run_one(a.server, wf)
            st = hist.get("status", {})
            if st.get("status_str") == "success":
                break
            print(tag, "attempt", attempt, json.dumps(st.get("messages", []))[:800], flush=True)
            time.sleep(20)
        meta.update({"wall_s": round(wall, 2), "status": st.get("status_str")})
        if meta["status"] == "success":
            f = hist["outputs"]["8"]["audio"][0]
            meta["audio"] = str(C.ARCH / "audio" / f.get("subfolder", "") / f["filename"])
        with open(C.ARCH / "logs/runs.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({k: v for k, v in meta.items() if k != "lyrics"}, ensure_ascii=False) + "\n")
        print(tag, meta["status"], meta["wall_s"], flush=True)
        if meta["status"] != "success":
            sys.exit(1)
        meta["workflow"] = wf
        (C.ARCH / "takes" / f"{tag}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
