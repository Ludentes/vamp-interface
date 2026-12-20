#!/usr/bin/env bash
# Guide for ACE cover from a staged draft: symbolic build with Awata Weak v3 (mature, clr 4; licence-clean, clearer
# than CHiAKi, exp_output/music_symbolic/ru_diction/report.md), flat tempo (exact score MIDI), default tessitura
# (median E4), build v2 defaults; then render_guides.py (dry vocal stem + steady accompaniment, 1-bar intro).
# Usage: [TESS=66] build_guide.sh VERSION DRAFT_NAME   (draft at data/song_spec/drafts/umka_VERSION/DRAFT_NAME.abc)
# TESS: target median MIDI pitch (build --tessitura); the build dir and guide get the suffix _t<TESS>.
set -uo pipefail
REPO=/home/newub/w/vamp-interface; cd "$REPO"
ver=$1 name=$2
tess=${TESS:-}; tag=$name${tess:+_t$tess}; targs=(); [ -n "$tess" ] && targs=(--tessitura "$tess")
A=exp_output/final_v3
export CUDA_VISIBLE_DEVICES="" OU_XDG_DATA=/home/newub/w/openutau/xdg-data-cand
CFG=$A/scripts/awata_mature.json
[ -f "$CFG" ] || echo '{"singer": "Awata Weak v3", "note_exp": {"clr": 4}, "curves": {}}' > "$CFG"
# The performance stage (Pianist Transformer, CPU) only shapes the piano, which the guide does not use (it takes the
# dry vocal stem and a synthetic steady accompaniment), and with --tempo flat the tempo map is constant. It took
# 15+ min per song on the shared CPU, so it is skipped: the score MIDI stands in for the performed MIDI.
OUT="$A/builds/$tag"
bash exp_output/music_symbolic/probes/uvrun.sh python -m scripts.music_symbolic.build \
  "data/song_spec/drafts/umka_$ver/$name.abc" --out "$OUT" --voice-config "$CFG" --tempo flat "${targs[@]}" --to score \
  > "$A/logs/build_$tag.log" 2>&1 || { echo "build $tag failed (score)"; exit 1; }
cp "$OUT/midi/piano_score.mid" "$OUT/midi/piano_mapped.mid"
echo '{"skipped": "performance stage skipped for the guide (build_guide.sh); piano_mapped.mid = piano_score.mid"}' > "$OUT/logs/perform.json"
bash exp_output/music_symbolic/probes/uvrun.sh python -m scripts.music_symbolic.build \
  "data/song_spec/drafts/umka_$ver/$name.abc" --out "$OUT" --voice-config "$CFG" --tempo flat "${targs[@]}" --from tempo --to mix \
  >> "$A/logs/build_$tag.log" 2>&1 || { echo "build $tag failed"; exit 1; }
bash exp_output/music_symbolic/probes/uvrun.sh python $A/scripts/render_guides.py "$OUT" "$tag" "$A/guides" \
  >> "$A/logs/build_$tag.log" 2>&1 || { echo "guide $tag failed"; exit 1; }
tail -n 1 "$A/logs/build_$tag.log"
