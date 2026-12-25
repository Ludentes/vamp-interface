#!/usr/bin/env bash
# English takes of the genre tune: voice-only guide, three descriptions, 8 seeds, as arm "v" of 2026-12-25-genre-scan.
# Settings: docs/guides/ace-cover-production-recipe.md (K=3, cs 1.0, jitter off; English lyrics "plain").
set -euo pipefail
cd /home/newub/w/vamp-interface; export PYTHONPATH=$PWD; R=exp_output/pipeline_runs/2026-12-25-lesson-voices; G=exp_output/pipeline_runs/2026-12-25-genre-scan
PY=.venv-music/bin/python; mkdir -p $R/guides $R/audio
$PY -m scripts.music_symbolic.guide $R/builds/scan_en scan_en_v $R/guides --acc none
g=scan_en_v_acc-none; cp $R/guides/${g}_score.mid $R/guides/${g}_score_sung.mid
$PY exp_output/ace_en_cover/scripts/make_guides.py $R/guides/$g.json orig $R/guides --name ${g}_full
export COVER_ARCH=$PWD/$R COVER_AUDIO=$PWD/$R/audio
systemd-run --user --unit=ace-lessons -p MemoryMax=32G --working-directory=/home/newub/w/ComfyUI /home/newub/w/ComfyUI/.venv/bin/python main.py --listen 127.0.0.1 --port 8246 --output-directory $PWD/$R/audio --disable-auto-launch
trap 'systemctl --user stop ace-lessons' EXIT
for i in $(seq 60); do curl -s -m 2 127.0.0.1:8246/system_stats >/dev/null && break; sleep 1; done
for c in rock pop bossa; do
  python3 $G/scripts/cover.py --server 127.0.0.1:8246 --guide $R/guides/${g}_full.json --lyrics $R/lyrics/scan.en.txt --lang en --lyric-mode plain --caption $c --jitter off \
    --noise-start 3 --strength 1.0 --seeds 1-8 --cell en_$c
done
