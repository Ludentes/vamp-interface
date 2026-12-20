#!/bin/bash
# Reproduce the TeleMelody spike end to end (install, EN baseline, RU template2melody, convert, score).
set -e
TM=/home/newub/w/telemelody; REPO=/home/newub/w/vamp-interface; H=$REPO/exp_output/song_spec/telemelody/helpers; O=$REPO/exp_output/song_spec/telemelody/outputs
if [ ! -d $TM/.venv ]; then
  mkdir -p $TM && cd $TM
  git clone --depth 1 --filter=blob:none --sparse https://github.com/microsoft/muzic.git && (cd muzic && git sparse-checkout set telemelody)
  mkdir -p ckpt && for f in lyric2rhythm_en_best.pt lyric2rhythm_zh_best.pt template2melody_best.pt; do curl -sL -o ckpt/$f https://huggingface.co/msramuzic/telemelody/resolve/main/$f; done
  uv venv --python 3.8 .venv
  uv pip install --python .venv/bin/python "torch==1.13.1" --index-url https://download.pytorch.org/whl/cpu
  uv pip install --python .venv/bin/python "fairseq==0.10.2" "numpy<1.24" mido tqdm "setuptools<70" "miditoolkit==0.1.16" scipy matplotlib pronouncing
fi
cd $TM
for l in en zh; do .venv/bin/python -I $H/convert_ckpt.py ckpt/lyric2rhythm_${l}_best.pt ckpt/lyric2rhythm_${l}_best.fs0102.pt; done
.venv/bin/python -I $H/setup_dirs.py $TM
for l in en zh; do ln -sf $TM/ckpt/lyric2rhythm_${l}_best.fs0102.pt muzic/telemelody/inferrence/checkpoints/lyric2rhythm_${l}/checkpoint_best.pt; done
cd $REPO
$TM/.venv/bin/python -I $H/build_en_input.py data/song_spec/lyrics/umka.en.txt data/song_spec/drafts/claude/en_A.lead $TM/muzic/telemelody/inferrence/data/en/umka -3
python3 $H/ru_template.py data/song_spec/lyrics/umka.ru.txt $O/ru_templates
cd $TM/muzic/telemelody/inferrence
PYTHONPATH=. ../../../.venv/bin/python $H/run_en.py lyric2rhythm_en template2melody test en_test 1
for s in 1 2 3; do
  for sec in verse chorus; do
    PYTHONPATH=. ../../../.venv/bin/python $H/run_en.py lyric2rhythm_en template2melody umka/$sec umka_${sec}_s$s $s
    mkdir -p $O/en_s$s && rm -rf $O/en_s$s/$sec && cp -r results/umka_${sec}_s$s $O/en_s$s/$sec
    mkdir -p $O/ru_s$s && PYTHONPATH=. ../../../.venv/bin/python $H/run_t2m.py $O/ru_templates/$sec.template.json $O/ru_s$s/$sec.raw.json $s
  done
done
cd $REPO; D=data/song_spec/drafts/telemelody; mkdir -p $D
for s in 1 2 3; do
  python3 $H/to_lead.py $D/en_T$s.lead data/song_spec/lyrics/umka.en.txt Eb 3 80 $O/en_s$s/verse/raw.json:verse $O/en_s$s/chorus/raw.json:chorus --header "TeleMelody EN baseline seed $s (lyric2rhythm_en + template2melody, chords from claude/en_A first-chord-per-bar, C->Eb +3)"
  python3 $H/to_lead.py $D/ru_T$s.lead data/song_spec/lyrics/umka.ru.txt Eb 3 80 $O/ru_s$s/verse.raw.json:verse $O/ru_s$s/chorus.raw.json:chorus --header "TeleMelody template2melody only, RU, seed $s; template hand-coded by helpers/ru_template.py (C major -> Eb +3); rhythm = model's"
  python3 $H/to_lead.py $D/ru_T${s}g.lead data/song_spec/lyrics/umka.ru.txt Eb 3 80 $O/ru_s$s/verse.raw.json:verse:$O/ru_templates/verse.template.json $O/ru_s$s/chorus.raw.json:chorus:$O/ru_templates/chorus.template.json --grid --header "TeleMelody RU seed $s pitches on OUR template rhythm grid (ru_template.py), C->Eb +3"
  for f in en_T$s ru_T$s ru_T${s}g; do python3 -m scripts.music_spec.compose $D/$f.lead; done
done
uv run --no-project --with pronouncing python -m scripts.music_spec.score_spec $D/*.abc --out $O/score_spec.json
uv run --no-project --with numpy python -m scripts.music_spec.phrase_check $D/*.abc --out $O/phrase_check.json
