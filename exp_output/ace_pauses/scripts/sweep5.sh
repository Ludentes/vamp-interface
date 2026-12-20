#!/usr/bin/env bash
# Round 5 (2026-12-21): (e) drier vocal in the caption, combined with the energy cells; RU first (66 and 72 s,
# Kirill preferred the RU 66 s render), then EN. Seeds 101-108. Captions verbatim; also in logs/generation.jsonl.
set -euo pipefail
cd "$(dirname "$0")/../../.."
G="python3 exp_output/ace_aas/scripts/run_generation.py --server 127.0.0.1:8199 --seeds ${SEEDS:-101-108} --sets umka --out exp_output/ace_pauses --lyrics-file data/song_spec/lyrics/umka.v2.{lang}.txt"
DRY="dry close-mic female vocal, minimal reverb, intimate"
BASE_DRY="romantic era art song, Chopin nocturne style, solo grand piano, expressive rubato, flowing arpeggiated left hand, ornamented melody, $DRY, gentle, wintry, New Year, 66 bpm"
CAP_A_DRY="romantic era art song, Chopin nocturne style, solo grand piano, full rich piano texture from the first bar, strong confident vocal entry right at the start, no long intro, flowing arpeggiated left hand, ornamented melody, $DRY, bright, wintry, New Year, 66 bpm"
CAP_B_DRY="romantic art song, Chopin-inspired, grand piano with steady drums and bass throughout, full arrangement from the first bar, strong vocal entry right at the start, no long intro, flowing arpeggiated piano, $DRY, wintry, New Year, 66 bpm"
CAP_A="romantic era art song, Chopin nocturne style, solo grand piano, full rich piano texture from the first bar, strong confident vocal entry right at the start, no long intro, flowing arpeggiated left hand, ornamented melody, warm female vocal, bright, wintry, New Year, 66 bpm"
CAP_B="romantic art song, Chopin-inspired, grand piano with steady drums and bass throughout, full arrangement from the first bar, strong vocal entry right at the start, no long intro, flowing arpeggiated piano, warm female vocal, wintry, New Year, 66 bpm"
# RU
$G --langs ru --seconds 66 --style "$BASE_DRY"  --suffix _v2dry_d66
$G --langs ru --seconds 66 --style "$CAP_B_DRY" --suffix _v2capBdry_d66
$G --langs ru --seconds 66 --style "$CAP_B"     --suffix _v2capB_d66
$G --langs ru --seconds 72 --style "$CAP_B_DRY" --suffix _v2capBdry_d72
$G --langs ru --seconds 66 --style "$CAP_A_DRY" --suffix _v2capAdry_d66
# EN
$G --langs en --seconds 72 --style "$CAP_A_DRY" --suffix _v2capAdry_d72
$G --langs en --seconds 72 --style "$CAP_B_DRY" --suffix _v2capBdry_d72
$G --langs en --seconds 72 --style "$BASE_DRY"  --suffix _v2dry_d72
