#!/usr/bin/env bash
# Round 4 (slow-start follow-up, 2026-12-21): Kirill: "First 40 seconds of very little is still weak."
# Cells, v2 lyrics, EN+RU, seeds 101-108. Captions logged verbatim here and in logs/generation.jsonl.
set -euo pipefail
cd "$(dirname "$0")/../../.."
G="python3 exp_output/ace_aas/scripts/run_generation.py --server 127.0.0.1:8199 --seeds ${SEEDS:-101-108} --sets umka --langs en,ru --out exp_output/ace_pauses"
V2='data/song_spec/lyrics/umka.v2.{lang}.txt'
# (b) captions. Base (shard STYLE): "romantic era art song, Chopin nocturne style, solo grand piano, expressive rubato,
# flowing arpeggiated left hand, ornamented melody, intimate warm female vocal, gentle, wintry, New Year, 66 bpm"
CAP_A="romantic era art song, Chopin nocturne style, solo grand piano, full rich piano texture from the first bar, strong confident vocal entry right at the start, no long intro, flowing arpeggiated left hand, ornamented melody, warm female vocal, bright, wintry, New Year, 66 bpm"
CAP_B="romantic art song, Chopin-inspired, grand piano with steady drums and bass throughout, full arrangement from the first bar, strong vocal entry right at the start, no long intro, flowing arpeggiated piano, warm female vocal, wintry, New Year, 66 bpm"
cell() { name=$1; shift; [ -n "${CELLS:-}" ] && [[ " $CELLS " != *" $name "* ]] && return 0; $G "$@"; }
# (a) shorter intro in the rule: 3 s -> 67 s
cell i3      --lyrics-file "$V2" --seconds auto --rule-intro 3 --suffix _v2_i3_d67
cell capA    --lyrics-file "$V2" --seconds 72 --style "$CAP_A" --suffix _v2capA_d72
cell capB    --lyrics-file "$V2" --seconds 72 --style "$CAP_B" --suffix _v2capB_d72
# (c) structure
cell hook    --lyrics-file 'exp_output/ace_pauses/lyrics/umka.v2.hookfirst.{lang}.txt' --seconds 72 --suffix _v2hook_d72
cell introtag --lyrics-file 'exp_output/ace_pauses/lyrics/umka.v2.introtag.{lang}.txt' --seconds 72 --suffix _v2introtag_d72
# (run with CELLS="i3 capA capB hook introtag"; combos and the dry-vocal cells are in sweep5.sh)
