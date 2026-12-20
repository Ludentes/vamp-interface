"""Melody-path test: ACE-Step 1.5 cover takes from the right / wrong accent guides (make_cover_guides.py).

Same graph as exp_output/ace_cover/scripts/run_cover.py in node mode (our AceStepCoverControl node, loaded by the
ComfyUI on :8202 from ~/w/ComfyUI/custom_nodes/ace_cover_control): cover_strength 1.0, timbre none, LM off
(generate_audio_codes=False: the guide is the plan), turbo AIO, shift 3, 8 euler steps, cfg 1.0. The caption is the
shard STYLE with the guide's bpm. ACE gets the SAME plain lyrics (marks removed) for both guides, so only the guide
differs; --text VARIANT feeds a variants.py marking instead (e.g. acute) to test text + melody together.
Usage: python gen_cover.py --langs ru,en --guides right,wrong --seeds 1-6 [--text plain] [--strength 1.0]
Takes: audio/cover/<tag>_00001_.flac; log logs/gen_cover.jsonl (with probe_lyrics = the RIGHT lyric file, so the
probe scores against the true lexical stress).
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COMFY = Path("/home/newub/w/ComfyUI")
sys.path.insert(0, str(HERE))
import variants  # noqa: E402
from gen_text import STYLE, post, run_one, saved_file  # noqa: E402


def stage_input(src: Path) -> str:
    h = hashlib.sha1(str(src.resolve()).encode()).hexdigest()[:8]
    dst = COMFY / "input/ace_stress" / f"{src.stem}_{h}{src.suffix}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        shutil.copy2(src, dst)
    return f"ace_stress/{dst.name}"


def workflow(meta: dict, lyr: str, seed: int, tag: str, strength: float) -> dict:
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ace_step_1.5_turbo_aio.safetensors"}},
        "2": {"class_type": "TextEncodeAceStepAudio1.5", "inputs": {
            "clip": ["1", 1], "tags": STYLE.replace("66 bpm", f"{meta['bpm']} bpm"), "lyrics": lyr, "seed": seed,
            "bpm": meta["bpm"], "duration": meta["seconds"], "timesignature": "4", "language": meta["lang"],
            "keyscale": meta["keyscale"], "generate_audio_codes": False, "cfg_scale": 2.0, "temperature": 0.85,
            "top_p": 0.9, "top_k": 0, "min_p": 0.0}},
        "3": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["2", 0]}},
        "4": {"class_type": "EmptyAceStep1.5LatentAudio", "inputs": {"seconds": meta["seconds"], "batch_size": 1}},
        "5": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "10": {"class_type": "LoadAudio", "inputs": {"audio": stage_input(Path(meta["guide_flac"]))}},
        "11": {"class_type": "VAEEncodeAudio", "inputs": {"audio": ["10", 0], "vae": ["1", 2]}},
        "20": {"class_type": "AceStepCoverControl", "inputs": {"model": ["5", 0], "guide": ["11", 0],
                                                               "cover_strength": strength, "timbre_mode": "none",
                                                               "timbre_crop": "3x10s"}},
        "6": {"class_type": "KSampler", "inputs": {
            "model": ["20", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0], "seed": seed,
            "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "7": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveAudio", "inputs": {"audio": ["7", 0], "filename_prefix": f"cover/{tag}"}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="127.0.0.1:8202")
    ap.add_argument("--langs", default="ru,en")
    ap.add_argument("--guides", default="right,wrong")
    ap.add_argument("--seeds", default="1-6")
    ap.add_argument("--text", default="plain")
    ap.add_argument("--strength", type=float, default=1.0)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    (ARCH / "scripts/workflows").mkdir(parents=True, exist_ok=True)
    for lang in a.langs.split(","):
        for seed in range(lo, hi + 1):
            for g in a.guides.split(","):
                meta = json.loads((ARCH / "guides" / f"{lang}_{g}_score.json").read_text())
                right_lyr = meta["probe_lyrics_right"]
                lyr = variants.convert(Path(right_lyr).read_text(encoding="utf-8"), a.text)
                stag = "" if a.strength == 1.0 else f"_cs{a.strength:g}"
                tag = f"cover_{lang}_{g}_{a.text}{stag}_s{seed}"
                if any(json.loads(l).get("tag") == tag and json.loads(l).get("status") == "success"
                       for l in (ARCH / "logs/gen_cover.jsonl").open() if l.strip()) \
                        if (ARCH / "logs/gen_cover.jsonl").exists() else False:
                    print("skip", tag)
                    continue
                wf = workflow(meta, lyr, seed, tag, a.strength)
                (ARCH / "scripts/workflows" / f"{tag}.api.json").write_text(json.dumps(wf, ensure_ascii=False, indent=1))
                for attempt in range(6):
                    hist, wall = run_one(a.server, wf)
                    st = hist.get("status", {})
                    if st.get("status_str") == "success":
                        break
                    print(tag, "error, retry", attempt + 1, json.dumps(st.get("messages", []))[-400:], flush=True)
                    time.sleep(45)
                rec = {"tag": tag, "lang": lang, "variant": f"guide_{g}_{a.text}{stag}", "guide": g, "text": a.text,
                       "strength": a.strength, "seed": seed, "seconds": meta["seconds"], "lyrics": lyr,
                       "probe_lyrics": right_lyr, "audio": saved_file(hist), "wall_s": round(wall, 2),
                       "status": st.get("status_str")}
                with open(ARCH / "logs/gen_cover.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(tag, rec["status"], rec["wall_s"], rec["audio"], flush=True)


if __name__ == "__main__":
    main()
