"""[spike_combine scratch copy of spike_channel_split/scripts/run_cover_split.py, itself a copy of fundamentals_acceptance/scripts/run_cover.py.
Changes: --band-guide (second guide JSON) and --switch S: two AceStepCoverControl nodes (20 = --guide voice, 21 = --band-guide) and two
chained KSamplerAdvanced on the 8-step schedule: node 6a from --noise-start to S with model 20, add_noise enable,
return_with_leftover_noise enable; node 6 from S to the end with model 21, add_noise disable. Start latent = --guide encoded (node 11),
noised at K by node 6a. --control: model 20 on both halves (checks that chaining equals one sampler). Guides must share length and time origin.]
Electro-swing acceptance run driver (copied from exp_output/guide_pitch_p1/scripts/run_cover.py; port 8243, input
subfolder electro_swing, and a --plain mode: ACE text2music with the guide's bpm/seconds/keyscale, LM audio codes on,
no guide audio, as final_v3/scripts/run_ace.py plain). Original header:
RU-cover spike driver: ACE-Step 1.5 cover from a guide JSON (make_guides.py or final_v3), any lyric file.

Same workflow and settings as exp_output/final_v3/scripts/run_ace.py cover mode (turbo AIO, shift 3, 8 euler steps,
cfg 1.0, LM off, AceStepCoverControl, AAS node), with: the lyric file given explicitly (so an excerpt or another
language's lyrics can be used with any guide), the language given explicitly, this archive's paths and port 8241 (copied from exp_output/ace_en_cover; only port and input subfolder changed),
and extra node inputs when the cover node offers them (--source).

Usage: python run_cover.py --guide G.json --lyrics FILE --lang ru --lyric-mode acute --strength 1.0
          --caption capA_dry --seeds 1-4 [--timbre-ref REF.flac] [--cell NAME] [--source fsq|raw]
Tag: <cell>_s<seed> (cell defaults to guide name + settings). Takes: audio/cover/<tag>_00001.flac, takes/<tag>.json,
aas/<tag>.json (git-ignored), logs/runs.jsonl. A take whose JSON exists is skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
import os
ARCH = Path(os.environ["COVER_ARCH"]).resolve()
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "exp_output/final_v3/scripts"))
import ace_common as C  # noqa: E402
import run_ace as RA  # noqa: E402

COMFY = Path("/home/newub/w/ComfyUI")


def stage_input(src: Path) -> str:
    h = hashlib.sha1(str(Path(src).resolve()).encode()).hexdigest()[:8]
    dst = COMFY / "input/fundamentals" / f"{Path(src).stem}_{h}{Path(src).suffix}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_mtime < Path(src).stat().st_mtime:
        shutil.copy2(src, dst)
    return f"fundamentals/{dst.name}"


def lyric_text(path: str, mode: str) -> str:
    return C.ace_lyrics.load_ace_lyrics(Path(path), mode)


def check_guides(a):
    import soundfile as sf
    g = json.loads(Path(a.guide).read_text()); g2 = json.loads(Path(a.band_guide).read_text())
    for k in ("seconds", "bpm", "keyscale", "first_note_s", "n_notes", "vocal_median"):
        if g.get(k) != g2.get(k):
            sys.exit(f"REFUSE: guides differ in {k}: {g.get(k)} vs {g2.get(k)}")
    i1, i2 = sf.info(g["audio"]), sf.info(g2["audio"])
    if i1.frames != i2.frames or i1.samplerate != i2.samplerate:
        sys.exit(f"REFUSE: audio length differs {i1.frames}@{i1.samplerate} vs {i2.frames}@{i2.samplerate}")


def workflow(a, seed, tag):
    g = json.loads(Path(a.guide).read_text())
    lyr = lyric_text(a.lyrics, a.lyric_mode)
    bpm, seconds, keyscale = g["bpm"], round(g["seconds"], 2), g["keyscale"]
    tags = C.caption(a.caption, bpm)
    wf = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ace_step_1.5_turbo_aio.safetensors"}},
          "2": {"class_type": "TextEncodeAceStepAudio1.5", "inputs": {
              "clip": ["1", 1], "tags": tags, "lyrics": lyr, "seed": seed, "bpm": bpm, "duration": seconds,
              "timesignature": g.get("ace_timesignature", "4"), "language": a.ace_lang or a.lang, "keyscale": keyscale, "generate_audio_codes": a.plain,
              "cfg_scale": 2.0, "temperature": 0.85, "top_p": 0.9, "top_k": 0, "min_p": 0.0}},
          "3": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["2", 0]}},
          "5": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": RA.SHIFT}},
          "7": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
          "8": {"class_type": "SaveAudio", "inputs": {"audio": ["7", 0], "filename_prefix": f"cover/{tag}"}},
          **({} if a.plain else {"10": {"class_type": "LoadAudio", "inputs": {"audio": stage_input(Path(g["audio"]))}},
          "11": {"class_type": "VAEEncodeAudio", "inputs": {"audio": ["10", 0], "vae": ["1", 2]}}})}
    inp = {"model": ["5", 0], "guide": ["11", 0], "cover_strength": a.strength,
           "timbre_mode": "reference" if a.timbre_ref else "none", "timbre_crop": "3x10s"}
    if a.source != "fsq":
        inp["source"] = a.source
    if a.timbre_ref:
        wf["13"] = {"class_type": "LoadAudio", "inputs": {"audio": stage_input(Path(a.timbre_ref))}}
        wf["14"] = {"class_type": "VAEEncodeAudio", "inputs": {"audio": ["13", 0], "vae": ["1", 2]}}
        inp["timbre"] = ["14", 0]
    wf["20"] = {"class_type": "AceStepCoverControl", "inputs": inp}
    if a.plain:
        del wf["20"]
    wf["4"] = {"class_type": "EmptyAceStep1.5LatentAudio", "inputs": {"seconds": seconds, "batch_size": 1}}
    wf["6"] = {"class_type": "KSampler", "inputs": {
        "model": ["5", 0] if a.plain else ["20", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0], "seed": seed,
        "steps": RA.STEPS, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}}
    g2 = json.loads(Path(a.band_guide).read_text())
    wf["16"] = {"class_type": "LoadAudio", "inputs": {"audio": stage_input(Path(g2["audio"]))}}
    wf["17"] = {"class_type": "VAEEncodeAudio", "inputs": {"audio": ["16", 0], "vae": ["1", 2]}}
    wf["21"] = {"class_type": "AceStepCoverControl", "inputs": {**inp, "model": ["5", 0], "guide": ["17", 0]}}
    wf["19"] = {"class_type": "KSamplerAdvanced", "inputs": {
        "model": ["20", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["11", 0],
        "add_noise": "enable", "noise_seed": seed, "steps": RA.STEPS, "cfg": 1.0, "sampler_name": "euler",
        "scheduler": "simple", "start_at_step": a.noise_start, "end_at_step": a.switch,
        "return_with_leftover_noise": "enable"}}
    wf["6"] = {"class_type": "KSamplerAdvanced", "inputs": {
        "model": ["20", 0] if a.control else ["21", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["19", 0],
        "add_noise": "disable", "noise_seed": seed, "steps": RA.STEPS, "cfg": 1.0, "sampler_name": "euler",
        "scheduler": "simple", "start_at_step": a.switch, "end_at_step": 10000,
        "return_with_leftover_noise": "disable"}}
    if not a.no_aas:
        wf["9"] = {"class_type": "AceStepLyricCoverage", "inputs": {
            "model": ["5", 0], "clip": ["1", 1], "positive": ["2", 0], "latent": ["6", 0], "lyrics": lyr,
            "language": a.ace_lang or a.lang, "inference_steps": 8, "noise_seed": 42,
            "save_path": str(ARCH / "aas" / f"{tag}.json")}}
    meta = {"tag": tag, "cell": a.cell, "seed": seed, "guide": str(Path(a.guide).resolve()), "guide_audio": g["audio"],
            "score_midi": g["score_midi"], "lyrics_file": str(Path(a.lyrics).resolve()), "lang": a.lang, "ace_lang": a.ace_lang or a.lang,
            "lyric_mode": a.lyric_mode, "strength": a.strength, "caption": a.caption, "caption_text": tags,
            "timbre_ref": a.timbre_ref, "source": a.source,
            "noise_start": a.noise_start, "band_guide": a.band_guide, "band_guide_audio": g2["audio"], "switch": a.switch, "control": a.control, "plain": a.plain, "bpm": bpm, "seconds": seconds, "keyscale": keyscale,
            "lyrics": lyr}
    return wf, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="127.0.0.1:8244")
    ap.add_argument("--guide", required=True)
    ap.add_argument("--lyrics", required=True)
    ap.add_argument("--lang", choices=["ru", "en"], required=True)
    ap.add_argument("--ace-lang", default=None, help="language sent to ACE (default --lang; --lang is the scoring "
                    "language)")
    ap.add_argument("--lyric-mode", choices=list(C.ace_lyrics.MODES), default="plain")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--caption", choices=list(C.CAPTIONS), default="capA_dry")
    ap.add_argument("--timbre-ref", default=None)
    ap.add_argument("--source", choices=["fsq", "raw"], default="fsq")
    ap.add_argument("--noise-start", type=int, default=0, help="start from the noised guide at this step (0 = noise)")
    ap.add_argument("--band-guide", default=None, help="guide JSON for the second (band) cover node, used from --switch")
    ap.add_argument("--switch", type=int, default=5, help="step S at which the second half starts")
    ap.add_argument("--control", action="store_true", help="voice model on both halves")
    ap.add_argument("--seeds", default="1-4")
    ap.add_argument("--cell", default=None)
    ap.add_argument("--no-aas", action="store_true")
    ap.add_argument("--plain", action="store_true", help="text2music with the guide's bpm/seconds/keyscale, no guide audio")
    a = ap.parse_args(argv)
    g = json.loads(Path(a.guide).read_text())
    if not a.band_guide or not a.noise_start:
        sys.exit("chain driver needs --band-guide and --noise-start")
    check_guides(a)
    if a.plain:
        a.cell = a.cell or f"plain_{g['name']}_{a.lang}_{a.lyric_mode}_{a.caption}"
    a.cell = a.cell or (f"{g['name']}_{a.lang}_{a.lyric_mode}_{a.caption}_cs{a.strength:.2f}"
                        + (f"_t-{RA.timbre_label(a.timbre_ref)}" if a.timbre_ref else "")
                        + (f"_src-{a.source}" if a.source != "fsq" else "")
                        + (f"_al-{a.ace_lang}" if a.ace_lang and a.ace_lang != a.lang else "")
                        + (f"_ns{a.noise_start}" if a.noise_start else ""))
    for d in ("takes", "logs", "aas"):
        (ARCH / d).mkdir(exist_ok=True)
    lo, hi = (int(x) for x in a.seeds.split("-"))
    for seed in range(lo, hi + 1):
        tag = f"{a.cell}_s{seed}"
        if (ARCH / "takes" / f"{tag}.json").exists():
            print("skip", tag)
            continue
        wf, meta = workflow(a, seed, tag)
        for attempt in range(3):
            hist, wall = RA.run_one(a.server, wf)
            st = hist.get("status", {})
            if st.get("status_str") == "success":
                break
            print(tag, "attempt", attempt, json.dumps(st.get("messages", []))[:800], flush=True)
            time.sleep(10)
        meta.update({"wall_s": round(wall, 2), "status": st.get("status_str")})
        if meta["status"] == "success":
            f = hist["outputs"]["8"]["audio"][0]
            meta["audio"] = str(Path(os.environ.get("COVER_AUDIO", str(ARCH / "audio"))) / f.get("subfolder", "") / f["filename"])
        with open(ARCH / "logs/runs.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({k: v for k, v in meta.items() if k != "lyrics"}, ensure_ascii=False) + "\n")
        print(tag, meta["status"], meta["wall_s"], flush=True)
        if meta["status"] != "success":
            sys.exit(1)
        meta["workflow"] = wf
        (ARCH / "takes" / f"{tag}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
