"""Separate the vocal stem of an ACE take to use as a timbre reference.

Model: vocals_mel_band_roformer.ckpt from ComfyUI's models/audio_separator (the one the scripts/music_eval harness
uses), via python-audio-separator 0.39 (env: scripts/music_eval/uvrun.sh). No download.
Usage: bash scripts/music_eval/uvrun.sh python exp_output/ace_cover/scripts/separate_ref.py IN.flac [IN2 ...] OUT_DIR
"""
import sys
from pathlib import Path

from audio_separator.separator import Separator

out = Path(sys.argv[-1])
out.mkdir(parents=True, exist_ok=True)
sep = Separator(output_dir=str(out), output_format="FLAC", output_single_stem="vocals",
                model_file_dir="/home/newub/w/ComfyUI/models/audio_separator")
sep.load_model(model_filename="vocals_mel_band_roformer.ckpt")
for src in map(Path, sys.argv[1:-1]):
    if (out / f"{src.stem}_vocals.flac").exists():
        continue
    print(sep.separate(str(src), {"Vocals": src.stem + "_vocals"}), flush=True)
