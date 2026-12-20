"""Text-path test: each lyric marking variant x seeds through ACE-Step 1.5 turbo AIO text2music.

Settings copied from exp_output/ace_aas/scripts/run_generation.py (not imported: another agent edits it): turbo AIO,
shard STYLE caption, bpm 66, Eb major, 4/4, LM cfg 2.0 / T 0.85 / top_p 0.9, shift 3, 8 euler steps, cfg 1.0, same
seed for LM and KSampler, AAS node on the result. Duration = duration_rule (6 lines x 2 bars at 66 bpm + 14 s = 58 s):
shorter lengths make ACE cram or drop lines, which would confound the stress measurement.

Usage: python gen_text.py --server 127.0.0.1:8202 --langs ru,en --seeds 1-5 [--variants plain,acute,...]
Writes audio to ComfyUI's output dir (exp_output/ace_stress/audio/text/<tag>_00001_.flac), AAS JSON to
exp_output/ace_stress/aas/<tag>.json, workflows to scripts/workflows/, log to logs/gen_text.jsonl.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import variants  # noqa: E402

STYLE = ("romantic era art song, Chopin nocturne style, solo grand piano, expressive rubato, "
         "flowing arpeggiated left hand, ornamented melody, intimate warm female vocal, "
         "gentle, wintry, New Year, 66 bpm")   # = scripts/music_pipeline_shard/build_workflow.py STYLE
BPM = 66
VARIANTS = {"ru": ["plain", "plain_e", "acute", "caps", "plus", "lengthen", "hyphen", "respell", "latin_acute", "latin_plain"],
            "en": ["plain", "acute", "caps", "plus", "lengthen", "hyphen"]}


def duration_rule(lyrics: str, bpm: int = BPM, intro_s: float = 8.0, outro_s: float = 6.0) -> float:
    n = sum(1 for l in lyrics.splitlines() if l.strip() and not l.strip().startswith("["))
    return float(round(n * 2 * 4 * 60.0 / bpm + intro_s + outro_s))


def workflow(lyr: str, lang: str, seed: int, seconds: float, tag: str, sub: str = "text") -> dict:
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ace_step_1.5_turbo_aio.safetensors"}},
        "2": {"class_type": "TextEncodeAceStepAudio1.5", "inputs": {
            "clip": ["1", 1], "tags": STYLE, "lyrics": lyr, "seed": seed, "bpm": BPM,
            "duration": seconds, "timesignature": "4", "language": lang, "keyscale": "Eb major",
            "generate_audio_codes": True, "cfg_scale": 2.0, "temperature": 0.85, "top_p": 0.9,
            "top_k": 0, "min_p": 0.0}},
        "3": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["2", 0]}},
        "4": {"class_type": "EmptyAceStep1.5LatentAudio", "inputs": {"seconds": seconds, "batch_size": 1}},
        "5": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "6": {"class_type": "KSampler", "inputs": {
            "model": ["5", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0],
            "seed": seed, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "7": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveAudio", "inputs": {"audio": ["7", 0], "filename_prefix": f"{sub}/{tag}"}},
        "9": {"class_type": "AceStepLyricCoverage", "inputs": {
            "model": ["5", 0], "clip": ["1", 1], "positive": ["2", 0], "latent": ["6", 0], "lyrics": lyr,
            "language": lang, "inference_steps": 8, "noise_seed": 42,
            "save_path": str(OUT / "aas" / f"{tag}.json")}},
    }


def post(server, path, data=None):
    req = urllib.request.Request(f"http://{server}{path}", data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def run_one(server, wf):
    pid = post(server, "/prompt", {"prompt": wf})["prompt_id"]
    t0 = time.time()
    while True:
        time.sleep(1.0)
        h = post(server, f"/history/{pid}")
        if pid in h:
            return h[pid], time.time() - t0
        if time.time() - t0 > 1800:
            raise TimeoutError(pid)


def saved_file(hist) -> str | None:
    for node in hist.get("outputs", {}).values():
        for a in node.get("audio", []):
            return f"{a.get('subfolder', '')}/{a['filename']}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="127.0.0.1:8202")
    ap.add_argument("--seeds", default="1-5")
    ap.add_argument("--langs", default="ru,en")
    ap.add_argument("--variants", default=None)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    for d in ("aas", "scripts/workflows", "logs"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    for lang in a.langs.split(","):
        src = (OUT / f"lyrics/stress_test.{lang}.txt").read_text(encoding="utf-8")
        vs = a.variants.split(",") if a.variants else VARIANTS[lang]
        for seed in range(lo, hi + 1):          # seed-major: a partial run still covers every variant
            for var in vs:
                tag = f"{lang}_{var}_s{seed}"
                if (OUT / "aas" / f"{tag}.json").exists():
                    print("skip", tag)
                    continue
                lyr = variants.convert(src, var)
                secs = duration_rule(lyr)
                wf = workflow(lyr, lang, seed, secs, tag)
                (OUT / "scripts/workflows" / f"{tag}.api.json").write_text(
                    json.dumps(wf, ensure_ascii=False, indent=1), encoding="utf-8")
                for attempt in range(6):          # the GPU is shared: retry after an OOM from another job
                    hist, wall = run_one(a.server, wf)
                    st = hist.get("status", {})
                    if st.get("status_str") == "success":
                        break
                    print(tag, "error, retry", attempt + 1, flush=True)
                    time.sleep(45)
                rec = {"tag": tag, "lang": lang, "variant": var, "seed": seed, "seconds": secs, "lyrics": lyr,
                       "audio": saved_file(hist), "wall_s": round(wall, 2), "status": st.get("status_str")}
                with open(OUT / "logs/gen_text.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(tag, rec["status"], rec["wall_s"], rec["audio"], flush=True)
                if rec["status"] != "success":
                    print(json.dumps(st.get("messages", []), ensure_ascii=False)[:2000])
                    sys.exit(1)


if __name__ == "__main__":
    main()
