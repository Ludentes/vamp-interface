"""Control (f): post-process de-reverb of a render's vocal, remixed with its own instrumental.

render --[vocals_mel_band_roformer (Kim), local ComfyUI models/audio_separator]--> vocals + instrumental
vocals --[dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050 (audio-separator download)]--> noreverb
Same two-model chain as scripts/music_pipeline_shard/clean_vocals.py (separation model differs: the local Kim
vocals model instead of the shard's FT2 bleedless, which is not on this PC).

Remixes (stereo, 44.1 kHz), each written to audio/songs/ under a new tag so the normal scoring runs on it:
  <tag>dry : instrumental + noreverb x g, g matching the noreverb vocal's p90 frame level (20 ms frames) to the
             separated wet vocal's p90, i.e. the vocal sits at the same level, only without the tail
  <tag>half: instrumental + 0.5 x wet + 0.5 x (noreverb x g)  (half the reverb)
AAS JSON and lyric text are copied from the source render (ACE's output is unchanged; only the mix is).
All intermediate stems are kept in audio/dereverb/<tag>/.

Run: bash scripts/music_eval/uvrun.sh python -I exp_output/ace_pauses/scripts/dereverb_remix.py [--no-remix] <tag> [<tag> ...]
     (the harness env has audio-separator 0.39 + torch cu128; used read-only)
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "exp_output/ace_pauses"
MDIR = A / "models"
LOCAL = Path("/home/newub/w/ComfyUI/models/audio_separator")
SEP_MODEL = "vocals_mel_band_roformer.ckpt"
DEREV_MODEL = "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt"


def p90_db(x, sr):
    m = x.mean(1) if x.ndim == 2 else x
    n = int(sr * 0.02)
    k = len(m) // n
    return float(np.percentile(10 * np.log10(np.mean(m[: k * n].reshape(k, n) ** 2, axis=1) + 1e-12), 90))


def pick(files, tag):
    return next(f for f in files if f"_({tag})_" in Path(f).name.lower())


def main():
    from audio_separator.separator import Separator
    MDIR.mkdir(exist_ok=True)
    for f in (SEP_MODEL, SEP_MODEL.replace(".ckpt", ".yaml")):
        if not (MDIR / f).exists():
            (MDIR / f).symlink_to(LOCAL / f)
    log = []
    no_remix = "--no-remix" in sys.argv  # stems only (for reverb_share.py)
    for tag in [a for a in sys.argv[1:] if not a.startswith("--")]:
        src = A / "audio/songs" / f"{tag}_00001.flac"
        work = A / "audio/dereverb" / tag
        work.mkdir(parents=True, exist_ok=True)
        sep = Separator(model_file_dir=str(MDIR), output_dir=str(work), output_format="FLAC", sample_rate=44100,
                        log_level=30)
        sep.load_model(model_filename=SEP_MODEL)
        files = [str(work / Path(x).name) for x in sep.separate(str(src))]
        voc = pick(files, "vocals")
        inst = next(x for x in files if x != voc)  # the Kim model names the accompaniment "(other)"
        sep2 = Separator(model_file_dir=str(MDIR), output_dir=str(work), output_format="FLAC", sample_rate=44100,
                         log_level=30)
        sep2.load_model(model_filename=DEREV_MODEL)
        files2 = [str(work / Path(x).name) for x in sep2.separate(voc)]
        nor = pick(files2, "noreverb")
        if no_remix:
            continue
        w, sr = sf.read(voc, always_2d=True)
        i, _ = sf.read(inst, always_2d=True)
        d, _ = sf.read(nor, always_2d=True)
        n = min(len(w), len(i), len(d))
        w, i, d = w[:n], i[:n], d[:n]
        g = 10 ** ((p90_db(w, sr) - p90_db(d, sr)) / 20)
        lang = tag.split("_")[1]
        base, seed = tag.rsplit("_s", 1)
        for kind, mix in (("dry", i + d * g), ("half", i + 0.5 * w + 0.5 * d * g)):
            pk = np.abs(mix).max()
            if pk > 0.99:
                mix = mix * (0.99 / pk)
            new = f"{base}derev{kind}_s{seed}"
            sf.write(A / "audio/songs" / f"{new}_00001.flac", mix.astype(np.float32), sr)
            shutil.copy(A / "aas" / f"{tag}.json", A / "aas" / f"{new}.json")
            suf = base[len(f"umka_{lang}"):]
            shutil.copy(A / "scripts/workflows" / f"lyrics_umka_{lang}{suf}.txt",
                        A / "scripts/workflows" / f"lyrics_umka_{lang}{suf}derev{kind}.txt")
            log.append({"src": tag, "out": new, "vocal_gain_db": round(20 * np.log10(g), 2), "peak_scaled": bool(pk > 0.99)})
            print(log[-1], flush=True)
    with open(A / "logs/dereverb.jsonl", "a") as fh:
        for l in log:
            fh.write(json.dumps(l) + "\n")


if __name__ == "__main__":
    main()
