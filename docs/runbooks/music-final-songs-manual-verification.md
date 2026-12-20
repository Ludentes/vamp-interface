---
status: live
topic: music-generation
---

# Final Umka songs: manual verification guide

What to check, in order, after the 2026-12-20 build. Decisions behind it: `docs/research/2026-12-20-final-songs-build-decisions.md`.
Everything runs from the repo root `~/w/vamp-interface`. Audio lives in git-ignored folders on this PC.

## Listen first (about 20 minutes)

1. Play the two finals, then the two alternates:
   ```
   xdg-open exp_output/music_symbolic/finals/umka_ru_final_ru_s5.mp3
   xdg-open exp_output/music_symbolic/finals/umka_en_final_en_s5.mp3
   xdg-open exp_output/music_symbolic/finals/umka_ru_alt_candidate_ru_S3.mp3
   xdg-open exp_output/music_symbolic/finals/umka_en_alt_candidate_en_S2.mp3
   ```
   For each, note: can you understand the words? Does the piano breathe with the voice (slowing at line ends)? Is
   the voice too loud or too quiet over the piano? Any clicks, glitches, robotic syllables?
2. Compare with the ACE-route song for the same lyrics (best of 16 seeds by the lyric-coverage score):
   ```
   xdg-open exp_output/ace_aas/audio/songs/umka_ru_s115_00001.flac
   xdg-open exp_output/ace_aas/audio/songs/umka_en_s115_00001.flac
   ```
   Which do you prefer, and why: diction, voice, timing, overall?
3. Rate the blind sung pack (drafts only, plain "ah" voice): fill
   `exp_output/song_spec/listening/staged-sung-2026-12-20/ratings.csv`, then
   ```
   uv run --no-project --with pronouncing --with numpy python -m scripts.music_spec.listening_pack approve --name staged-sung-2026-12-20
   ```
   Expected: `data/song_spec/approvals.json` gains entries for the eight drafts.

## Check the numbers

4. QC table of the four songs:
   ```
   cat exp_output/music_symbolic/qc_summary.md
   ```
   Expected: every song `pass`; LUFS −14.0; true peak ≤ −1.0 dBTP; 0 clipped samples; 0 master clicks.
5. Intelligibility against the ACE route, same Whisper method for all:
   ```
   python3 -c "import json; [print(r['name'], r['recall'], r.get('windows_dropped')) for r in json.load(open('exp_output/music_symbolic/probes/intelligibility_baseline_windows.json'))]"
   ```

## Rebuild (round trip)

6. Rebuild one song and compare its QC with the committed one:
   ```
   bash exp_output/music_symbolic/probes/uvrun.sh python -m scripts.music_symbolic.build data/song_spec/drafts/staged/en_S2.abc --out /tmp/claude-check/en_S2
   diff <(python3 -m json.tool exp_output/music_symbolic/en_S2/qc.json) <(python3 -m json.tool /tmp/claude-check/en_S2/qc.json)
   ```
   Expected: the same notes, overrides and gates; Whisper and onset numbers within a few percent (Pianist
   Transformer reproduces exactly only with torch 2.7.1+cpu and 8 threads). Full rebuild: `bash exp_output/music_symbolic/reproduce.sh`.
7. Tests:
   ```
   uv run --no-project --with pytest --with pronouncing --with numpy --with librosa --with music21 --with spacy python -m pytest tests/music_spec -q
   bash exp_output/music_symbolic/probes/uvrun.sh --with pytest python -m pytest tests/music_symbolic -q
   ```
   Expected: all pass (82 and 62 at the time of writing).

## Edge cases worth a try

8. A draft in 3/4 must be refused loudly by the symbolic build (only 4/4 is supported):
   `bash exp_output/music_symbolic/probes/uvrun.sh python -m scripts.music_symbolic.build <a 3/4 draft> --out /tmp/claude-check/x`.
9. Staged drafting of a new draft end to end (uses Kimi through the flat-fee key):
   ```
   python3 -m scripts.music_spec.staged_run --lang ru --name ru_S4 --idea "warmer, slower chorus"
   ```
   Expected: `data/song_spec/drafts/staged/ru_S4.*`, every stage logged in `exp_output/song_spec/staged/ru_S4/`.
