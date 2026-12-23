cd /home/newub/w/vamp-interface; F=exp_output/fundamentals_acceptance; T=$F/spike_gap_band
export COVER_ARCH=$PWD/$T COVER_AUDIO=$PWD/$T/audio; mkdir -p $T/audio/cover $T/results/harness
for a in v:v_acc-none g:g_acc-texture d:d_acc-texture; do python3 $F/scripts/run_cover_remote.py --server 192.168.87.25:8188 --guide $T/guides/${a#*:}_full.json --lyrics data/song_spec/lyrics/umka_jazz.ru.txt --lang ru --lyric-mode acute --caption jazz_swing --strength 1.0 --noise-start 3 --seeds 1-8 --cell gap${a%%:*}_k3; done
for a in v g d; do python3 $F/scripts/score.py "gap${a}_k3_s*"; done
