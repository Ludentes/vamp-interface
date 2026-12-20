"""Vocal cleaning before RVC (runs on the shard in C:\\lab\\music\\sep\\.venv, GPU).

song --[Kim FT2 bleedless]--> vocals --[anvuew de-reverb, less aggressive]--> noreverb
(Gabox denoise-debleed was dropped: it is an instrumental-target model, so it is mis-routed on vocals and redundant
after the anvuew checkpoint, which also strips separation residue; see docs/research/sources/2026-12-20-music-pipeline-arch/report-separation.md)
Every stem of every step is kept; models.sha256 records the downloaded checkpoints (they are pickles, so we keep the hash).

Usage: python -I clean_vocals.py <song.flac> <work_dir>
"""
import hashlib
import json
import sys
import time
from pathlib import Path

from audio_separator.separator import Separator

MODELS = Path(r"C:\lab\music\sep\models")
STEPS = [
    ("1_sep", "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt", ("vocals",)),
    ("2_dereverb", "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt", ("noreverb",)),
]


def pick(files, wanted):
    low = [(f, Path(f).name.lower()) for f in files]
    for w in wanted:
        for f, n in low:
            if f"({w})" in n:
                return f
    raise SystemExit(f"no stem among {wanted} in {files}")


def main():
    src, work = Path(sys.argv[1]), Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    log, cur = [], src
    for tag, model, wanted in STEPS:
        out = work / tag
        out.mkdir(exist_ok=True)
        sep = Separator(output_dir=str(out), output_format="FLAC", model_file_dir=str(MODELS), sample_rate=44100)
        t = time.time()
        sep.load_model(model_filename=model)
        files = [str(out / Path(f).name) for f in sep.separate(str(cur))]
        chosen = pick(files, wanted)
        log.append({"step": tag, "model": model, "input": str(cur), "outputs": files, "chosen": chosen,
                    "seconds": round(time.time() - t, 1)})
        print(json.dumps(log[-1]), flush=True)
        cur = Path(chosen)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(MODELS.glob("*.ckpt"))}
    (work / "clean_log.json").write_text(json.dumps({"steps": log, "final": str(cur), "model_sha256": hashes}, indent=1))
    print("FINAL", cur)


if __name__ == "__main__":
    main()
