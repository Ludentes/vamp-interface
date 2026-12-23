#!/usr/bin/env bash
# harness v1.4 (scripts/score.py), mix swing (scripts/swing_probe.py) for every take; guide harness for the P guides.
cd /home/newub/w/vamp-interface; F=exp_output/fundamentals_acceptance; S=$F/spike_blues_phrase
export COVER_ARCH=$PWD/$S
for a in p60 p76 p90 t90l; do .venv-music/bin/python $F/scripts/score.py "${a}_s*" || echo FAIL score $a; done
for a in p60:60 p76:76 p90:90 t90l:90; do
  n=${a%:*}; bpm=${a#*:}
  args=$(for s in 1 2 3 4 5 6 7 8; do python3 -c "import json;m=json.load(open('$S/takes/${n}_s$s.json'));print(m['tag']+'='+m['audio'])"; done)
  .venv-music/bin/python $F/scripts/swing_probe.py $bpm $S/results/swing_$n.json $args > $S/logs/swing_$n.log 2>&1 || echo FAIL swing $n
done
# guide harness, each against its own score MIDI
L=$S/results/batch_guides.csv
python3 - <<'P'
import csv, json
S = "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_phrase/"
with open(S + "results/batch_guides.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["label", "audio", "lang", "lyrics", "score"]); w.writeheader()
    for b in (60, 76, 90):
        g = json.load(open(S + f"guides/blues_p{b}_tr1_pexp60fixvib_acc-none_full.json"))
        w.writerow(dict(label=f"guide_p{b}", audio=g["audio"], lang="ru", score=g["score_midi"],
                        lyrics="/home/newub/w/vamp-interface/data/song_spec/lyrics/umka_blues.ru.txt"))
P
systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate --batch $PWD/$L --out-dir $PWD/$S/results/guide_harness >> $S/logs/harness.log 2>&1 || echo FAIL guides
