"""Generate ACE-Step 1.5 cover takes from our guides on a local ComfyUI (port 8201), stock or with our node.

ACE stays the generator; the guide only supplies the 5 Hz melody codes (cover source). Settings otherwise follow
exp_output/ace_aas/scripts/run_generation.py: turbo AIO checkpoint, shift 3, 8 euler steps, cfg 1.0, LM off
(generate_audio_codes=False: the guide is the plan). bpm / key / duration come from the guide (render_guides.py).

Modes:
  stock  ReferenceTimbreAudio(guide): guide = cover source AND timbre (ComfyUI's only cover path)
  node   AceStepCoverControl(guide, cover_strength, timbre_mode none|reference, timbre_crop)
Cover noise (upstream cover_noise_strength c > 0): KSamplerAdvanced from the VAE-encoded guide at start_at_step k.

Usage:
  python run_cover.py --song en --guide a_synth --mode node --strength 1.0 --timbre none --seeds 1-2
  python run_cover.py --song en --guide b_chiaki --mode stock --seeds 1-2
Takes: audio/takes/<tag>_00001.flac; per-take JSON (all settings) in takes/<tag>.json; log logs/cover_runs.jsonl.
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
REPO = ARCH.parents[1]
COMFY = Path("/home/newub/w/ComfyUI")
sys.path.insert(0, str(REPO / "scripts/music_pipeline_shard"))
import build_workflow as shard  # noqa: E402  read-only: STYLE caption

STEPS, SHIFT = 8, 3.0
V1_GUIDES = ["a_synth", "b_chiaki", "c_melody"]          # the score's own intro (control cell)
V2_GUIDES = ["a_steady", "b_steady", "c_trim"]           # 1-bar intro, steady accompaniment (render_guides_v2.py)
SONGS = {  # guide name, ACE language, keyscale matching the transposed guide (render_guides.py / progress.md)
    "en": {"guide": "umka_en_s5", "lang": "en", "keyscale": "D major", "lyrics": "data/song_spec/lyrics/umka.v2.en.txt"},
    "ru": {"guide": "umka_ru_s5", "lang": "ru", "keyscale": "A minor", "lyrics": "data/song_spec/lyrics/umka.v2.ru.txt"},
}
CAPTIONS = {
    "style": shard.STYLE,
    "low": shard.STYLE.replace("intimate warm female vocal", "intimate warm low female vocal, alto, chest voice, "
                                                             "low register"),
}


def clean_lyrics(path: Path) -> str:
    """Same cleaning as exp_output/ace_aas/scripts/run_generation.py:umka_lyrics (drop '+'/'-', keep tags)."""
    out = []
    for l in path.read_text(encoding="utf-8").splitlines():
        if not l.strip() or l.startswith(("#", "lang:")):
            continue
        if l.startswith("["):
            if out:
                out.append("")
            out.append(l.strip())
            continue
        out.append(l.replace("+", "").replace("-", "").replace(" — ", " - ").strip())
    return "\n".join(out)


def staged_name(src: Path) -> str:
    """Input-dir file name: stem + hash of the absolute path, so same-named files in different folders differ."""
    h = hashlib.sha1(str(Path(src).resolve()).encode()).hexdigest()[:8]
    return f"{Path(src).stem}_{h}{Path(src).suffix}"


def stage_input(src: Path) -> str:
    """Copy an audio file into ComfyUI's input/ace_cover/ (LoadAudio reads only from there)."""
    dst = COMFY / "input/ace_cover" / staged_name(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        shutil.copy2(src, dst)
    return f"ace_cover/{dst.name}"


def noise_start_step(c: float) -> int:
    """Same rule as cover_core.noise_start_step on the shift-3, 8-step simple schedule."""
    if c <= 0:
        return 0
    sig = [SHIFT * t / (1 + (SHIFT - 1) * t) for t in [1 - i / STEPS for i in range(STEPS)]]
    return min(range(STEPS), key=lambda i: abs(sig[i] - (1 - c)))


def workflow(a, seed: int, tag: str) -> dict:
    s = SONGS[a.song]
    v2 = a.guide in V2_GUIDES
    gmeta = json.loads((ARCH / "guides" / f"{s['guide']}_guide{'_v2' if v2 else ''}.json").read_text())
    gfile = ARCH / "guides" / f"{s['guide']}_{a.guide}.flac"
    seconds = round(gmeta["seconds"][a.guide if a.guide in gmeta["seconds"] else "a_synth"], 2)  # c_melody = a_synth
    lyr = clean_lyrics(REPO / s["lyrics"])
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ace_step_1.5_turbo_aio.safetensors"}},
        "2": {"class_type": "TextEncodeAceStepAudio1.5", "inputs": {
            "clip": ["1", 1], "tags": CAPTIONS[a.caption].replace("66 bpm", f"{gmeta['bpm']} bpm"), "lyrics": lyr,
            "seed": seed, "bpm": gmeta["bpm"], "duration": seconds, "timesignature": "4", "language": s["lang"],
            "keyscale": s["keyscale"], "generate_audio_codes": False, "cfg_scale": 2.0, "temperature": 0.85,
            "top_p": 0.9, "top_k": 0, "min_p": 0.0}},
        "3": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["2", 0]}},
        "4": {"class_type": "EmptyAceStep1.5LatentAudio", "inputs": {"seconds": seconds, "batch_size": 1}},
        "5": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": SHIFT}},
        "10": {"class_type": "LoadAudio", "inputs": {"audio": stage_input(gfile)}},
        "11": {"class_type": "VAEEncodeAudio", "inputs": {"audio": ["10", 0], "vae": ["1", 2]}},
        "7": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveAudio", "inputs": {"audio": ["7", 0], "filename_prefix": f"takes/{tag}"}},
    }
    pos, model = ["2", 0], ["5", 0]
    if a.mode == "stock":
        wf["12"] = {"class_type": "ReferenceTimbreAudio", "inputs": {"conditioning": ["2", 0], "latent": ["11", 0]}}
        pos = ["12", 0]
    else:
        inp = {"model": ["5", 0], "guide": ["11", 0], "cover_strength": a.strength, "timbre_mode": a.timbre_mode,
               "timbre_crop": a.timbre_crop}
        if a.timbre_mode == "reference":
            wf["13"] = {"class_type": "LoadAudio", "inputs": {"audio": stage_input(Path(a.timbre_ref))}}
            wf["14"] = {"class_type": "VAEEncodeAudio", "inputs": {"audio": ["13", 0], "vae": ["1", 2]}}
            inp["timbre"] = ["14", 0]
        wf["20"] = {"class_type": "AceStepCoverControl", "inputs": inp}
        model = ["20", 0]
    k = noise_start_step(a.noise)
    if k == 0:
        wf["6"] = {"class_type": "KSampler", "inputs": {
            "model": model, "positive": pos, "negative": ["3", 0], "latent_image": ["4", 0], "seed": seed,
            "steps": STEPS, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}}
    else:
        wf["6"] = {"class_type": "KSamplerAdvanced", "inputs": {
            "model": model, "positive": pos, "negative": ["3", 0], "latent_image": ["11", 0], "add_noise": "enable",
            "noise_seed": seed, "steps": STEPS, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
            "start_at_step": k, "end_at_step": 10000, "return_with_leftover_noise": "disable"}}
    meta = {"tag": tag, "song": a.song, "guide": a.guide, "guide_file": str(gfile), "mode": a.mode,
            "strength": a.strength if a.mode == "node" else 1.0, "noise": a.noise, "noise_start_step": k,
            "timbre_mode": a.timbre_mode if a.mode == "node" else "guide(stock,full)",
            "timbre_ref": a.timbre_ref if a.timbre_mode == "reference" else None, "timbre_crop": a.timbre_crop,
            "caption": a.caption, "seed": seed, "seconds": seconds, "bpm": gmeta["bpm"], "keyscale": s["keyscale"],
            "lyrics_file": s["lyrics"], "score_midi": gmeta["score_midi"]}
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


def make_tag(a, seed):
    t = f"umka_{a.song}_{a.guide}_{a.mode}"
    if a.mode == "node":
        ref = a.timbre_mode
        if a.timbre_mode == "reference":
            ref = Path(a.timbre_ref).stem.replace("_00001", "") + "-" + staged_name(Path(a.timbre_ref)).rsplit("_", 1)[1][:4]
        t += f"_cs{a.strength:.2f}_t-{ref}"
        if a.timbre_crop != "3x10s" and a.timbre_mode != "none":
            t += f"_{a.timbre_crop}"
    if a.noise > 0:
        t += f"_cn{a.noise:.2f}"
    if a.caption != "style":
        t += f"_c-{a.caption}"
    return f"{t}_s{seed}"


def saved_audio(hist: dict) -> str:
    """Path of the file SaveAudio (node 8) actually wrote, from the /history entry."""
    f = hist["outputs"]["8"]["audio"][0]
    return str(ARCH / "audio" / f.get("subfolder", "") / f["filename"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="127.0.0.1:8201")
    ap.add_argument("--song", choices=list(SONGS), required=True)
    ap.add_argument("--guide", choices=V1_GUIDES + V2_GUIDES, required=True)
    ap.add_argument("--mode", choices=["stock", "node"], default="node")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=0.0, help="upstream cover_noise_strength (0 = pure noise)")
    ap.add_argument("--timbre-mode", choices=["none", "reference", "guide"], default="none")
    ap.add_argument("--timbre-ref", default=None)
    ap.add_argument("--timbre-crop", choices=["3x10s", "first_30s", "full"], default="3x10s")
    ap.add_argument("--caption", choices=list(CAPTIONS), default="style")
    ap.add_argument("--seeds", default="1-2")
    a = ap.parse_args()
    if a.timbre_mode == "reference" and not a.timbre_ref:
        ap.error("--timbre-mode reference needs --timbre-ref")
    if not 0.0 <= a.strength <= 1.0 or not 0.0 <= a.noise < 1.0:
        ap.error("strength in [0,1], noise in [0,1)")
    (ARCH / "takes").mkdir(exist_ok=True)
    (ARCH / "logs").mkdir(exist_ok=True)
    lo, hi = (int(x) for x in a.seeds.split("-"))
    for seed in range(lo, hi + 1):
        tag = make_tag(a, seed)
        if (ARCH / "takes" / f"{tag}.json").exists():
            print("skip", tag)
            continue
        wf, meta = workflow(a, seed, tag)
        hist, wall = run_one(a.server, wf)
        st = hist.get("status", {})
        meta.update({"wall_s": round(wall, 2), "status": st.get("status_str"),
                     "workflow": wf})
        if meta["status"] == "success":
            meta["audio"] = saved_audio(hist)
        with open(ARCH / "logs/cover_runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({k: v for k, v in meta.items() if k != "workflow"}, ensure_ascii=False) + "\n")
        print(tag, meta["status"], meta["wall_s"], flush=True)
        if meta["status"] != "success":
            print(json.dumps(st.get("messages", []), ensure_ascii=False)[:3000])
            sys.exit(1)
        (ARCH / "takes" / f"{tag}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
