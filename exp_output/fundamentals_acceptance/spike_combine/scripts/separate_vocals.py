"""Scratch copy (spike_combine, from spike_carve_bass): separate the vocal of each audio with the repo's vocal separator (Kim vocals_mel_band_roformer via
audio-separator, as exp_output/ace_pauses/scripts/dereverb_remix.py step 1; models in ace_pauses/models). Output kept in
spike_carve_bass/vocals/<label>.flac (the instrumental is written next to it in vocals/_inst/).
Usage: bash scripts/music_eval/uvrun.sh python -I separate_vocals.py label=AUDIO ...   (repo root)"""
import sys, shutil
from pathlib import Path
from audio_separator.separator import Separator
R = Path("/home/newub/w/vamp-interface"); T = R / "exp_output/fundamentals_acceptance/spike_combine"
MDIR = R / "exp_output/ace_pauses/models"; work = T / "vocals/_work"; work.mkdir(parents=True, exist_ok=True)
(T / "vocals/_inst").mkdir(exist_ok=True)
sep = Separator(model_file_dir=str(MDIR), output_dir=str(work), output_format="FLAC", sample_rate=44100, log_level=30)
sep.load_model(model_filename="vocals_mel_band_roformer.ckpt")
for a in sys.argv[1:]:
    lab, path = a.split("=", 1)
    if (T / f"vocals/{lab}.flac").exists():
        continue
    # audio-separator names outputs from the input stem: copy under the label first
    src = work / f"{lab}.flac"; shutil.copy(path, src) if not path.endswith(".flac") else shutil.copy(path, src)
    files = [str(work / Path(x).name) for x in sep.separate(str(src))]
    voc = next(f for f in files if "(vocals)" in Path(f).name.lower()); inst = next(f for f in files if f != voc)
    shutil.move(voc, T / f"vocals/{lab}.flac"); shutil.move(inst, T / f"vocals/_inst/{lab}.flac"); src.unlink()
    print(lab, "ok", flush=True)
