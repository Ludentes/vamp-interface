cd /home/newub/w/vamp-interface
mkdir -p exp_output/song_spec/render/stems
for f in exp_output/song_spec/render/*.flac; do
  b=$(basename "$f" .flac)
  ls "exp_output/song_spec/render/stems/${b}_(vocals)"* >/dev/null 2>&1 && continue
  .venv-sep/bin/audio-separator "$f" -m vocals_mel_band_roformer.ckpt --single_stem Vocals \
    --output_dir exp_output/song_spec/render/stems --output_format WAV \
    --model_file_dir /home/newub/w/ComfyUI/models/audio_separator 2>&1 | tail -3
  echo "done $b"
done
