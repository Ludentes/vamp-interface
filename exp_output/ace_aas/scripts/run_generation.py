"""Generate N seeds per (lyric set, language) on a local ComfyUI and score each with the AAS node.

Settings are the shard run's (scripts/music_pipeline_shard/build_workflow.py): turbo AIO checkpoint, style tags,
bpm 66, Eb major, 4/4, 120 s, LM cfg 2.0 / T 0.85 / top_p 0.9, shift 3, 8 euler steps, cfg 1.0, same seed for
the LM (TextEncode) and the KSampler.

Lyric sets:
  full - the shard run's full song (build_workflow.LYRICS, 18 sung lines; the LM is known to drop lines here)
  umka - data/song_spec/lyrics/umka.<lang>.txt (verse 1 + chorus, 8 lines), stress '+' and syllable '-' removed

Usage: python run_generation.py --server 127.0.0.1:8199 --seeds 101-108 [--sets full,umka] [--langs en,ru]
       [--seconds 120 | --seconds auto] [--lyrics-file data/song_spec/lyrics/umka.v2.{lang}.txt]
       [--out exp_output/ace_pauses] [--suffix _d72]
Defaults reproduce the 2026-12-20 runs (120 s, umka.{lang}.txt, outputs under exp_output/ace_aas, no suffix).
--seconds auto applies duration_rule() (exp_output/ace_pauses/report.md): sung lines x 2 bars x 4 beats x 60/bpm
plus intro and outro, the length at which ACE stops filling the song with long instrumental gaps.
Writes workflow JSONs to exp_output/ace_aas/scripts/workflows/, AAS JSON to exp_output/ace_aas/aas/,
run log to exp_output/ace_aas/logs/generation.jsonl. Audio goes to ComfyUI's --output-directory.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "exp_output/ace_aas"
sys.path.insert(0, str(REPO / "scripts/music_pipeline_shard"))
import build_workflow as shard  # noqa: E402  (read-only import of the shard settings)

SECONDS = 120.0
BPM = 66
UMKA_LYRICS = "data/song_spec/lyrics/umka.{lang}.txt"


def duration_rule(lyrics: str, bpm: int = BPM, bars_per_line: int = 2, beats_per_bar: int = 4,
                  intro_s: float = 8.0, outro_s: float = 6.0) -> float:
    """Song length from the lyrics: each sung line gets bars_per_line bars, plus a short intro and outro.
    Rounded to whole seconds. See exp_output/ace_pauses/report.md for the sweep that chose the constants."""
    n = sum(1 for l in lyrics.splitlines() if l.strip() and not l.strip().startswith("["))
    return float(round(n * bars_per_line * beats_per_bar * 60.0 / bpm + intro_s + outro_s))


def umka_lyrics(lang: str, lyrics_file: str = UMKA_LYRICS) -> str:
    """Same cleaning as scripts/music_spec/yue2_draft.py:plain_lyrics: drop '+' and '-' marks, keep tags."""
    lines = (REPO / lyrics_file.format(lang=lang)).read_text(encoding="utf-8").splitlines()
    out = []
    for l in lines:
        if not l.strip() or l.startswith(("#", "lang:")):
            continue
        if l.startswith("["):
            if out:
                out.append("")
            out.append(l.strip())
            continue
        out.append(l.replace("+", "").replace("-", "").replace(" — ", " - ").strip())
    return "\n".join(out)


def lyrics_for(lset: str, lang: str, lyrics_file: str = UMKA_LYRICS) -> str:
    return shard.LYRICS[lang] if lset == "full" else umka_lyrics(lang, lyrics_file)


def workflow(lset: str, lang: str, seed: int, seconds: float = SECONDS, lyrics_file: str = UMKA_LYRICS,
             out: Path = OUT, suffix: str = "", style: str | None = None) -> dict:
    lyr = lyrics_for(lset, lang, lyrics_file)
    tag = f"{lset}_{lang}{suffix}_s{seed}"
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ace_step_1.5_turbo_aio.safetensors"}},
        "2": {"class_type": "TextEncodeAceStepAudio1.5", "inputs": {
            "clip": ["1", 1], "tags": style or shard.STYLE, "lyrics": lyr, "seed": seed, "bpm": 66,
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
        "8": {"class_type": "SaveAudio", "inputs": {"audio": ["7", 0], "filename_prefix": f"songs/{tag}"}},
        "9": {"class_type": "AceStepLyricCoverage", "inputs": {
            "model": ["5", 0], "clip": ["1", 1], "positive": ["2", 0], "latent": ["6", 0], "lyrics": lyr,
            "language": lang, "inference_steps": 8, "noise_seed": 42,
            "save_path": str(out / "aas" / f"{tag}.json")}},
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="127.0.0.1:8199")
    ap.add_argument("--seeds", default="101-108")
    ap.add_argument("--sets", default="full,umka")
    ap.add_argument("--langs", default="en,ru")
    ap.add_argument("--seconds", default=str(SECONDS), help="song length in s, or 'auto' for duration_rule()")
    ap.add_argument("--lyrics-file", default=UMKA_LYRICS, help="umka lyric file, '{lang}' is substituted")
    ap.add_argument("--out", default=str(OUT), help="archive dir for aas/, scripts/workflows/, logs/")
    ap.add_argument("--suffix", default="", help="appended to the lang in tags/filenames, e.g. _d72")
    ap.add_argument("--style", default=None, help="caption (ACE 'tags'); default: the shard STYLE")
    ap.add_argument("--rule-intro", type=float, default=8.0, help="intro seconds used by --seconds auto")
    a = ap.parse_args()
    OUTD = Path(a.out)
    if not OUTD.is_absolute():
        OUTD = REPO / OUTD
    lo, hi = (int(x) for x in a.seeds.split("-"))
    (OUTD / "aas").mkdir(parents=True, exist_ok=True)
    (OUTD / "scripts/workflows").mkdir(parents=True, exist_ok=True)
    (OUTD / "logs").mkdir(parents=True, exist_ok=True)
    for lset in a.sets.split(","):
        for lang in a.langs.split(","):
            (OUTD / "scripts/workflows" / f"lyrics_{lset}_{lang}{a.suffix}.txt").write_text(lyrics_for(lset, lang, a.lyrics_file), encoding="utf-8")
            for seed in range(lo, hi + 1):
                tag = f"{lset}_{lang}{a.suffix}_s{seed}"
                if (OUTD / "aas" / f"{tag}.json").exists():
                    print("skip", tag)
                    continue
                lyr = lyrics_for(lset, lang, a.lyrics_file)
                secs = duration_rule(lyr, intro_s=a.rule_intro) if a.seconds == "auto" else float(a.seconds)
                wf = workflow(lset, lang, seed, secs, a.lyrics_file, OUTD, a.suffix, a.style)
                (OUTD / "scripts/workflows" / f"{tag}.api.json").write_text(
                    json.dumps(wf, ensure_ascii=False, indent=1), encoding="utf-8")
                hist, wall = run_one(a.server, wf)
                status = hist.get("status", {})
                msgs = status.get("messages", [])
                rec = {"tag": tag, "seconds": secs, "lyrics_file": a.lyrics_file, "style": a.style or shard.STYLE, "wall_s": round(wall, 2), "status": status.get("status_str"),
                       "messages": [m for m in msgs if m[0] in ("execution_error", "execution_success",
                                                                  "execution_start")]}
                with open(OUTD / "logs/generation.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(tag, rec["status"], rec["wall_s"], flush=True)
                if rec["status"] != "success":
                    print(json.dumps(msgs, ensure_ascii=False)[:2000])
                    sys.exit(1)


if __name__ == "__main__":
    main()
