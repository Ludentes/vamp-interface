# ace_en_cover: the RU noised-start cover fix, run on the English Umka songs

Append-only log.

- **2026-12-21 setup.** Read `exp_output/ace_ru_cover/report.md`, `docs/research/2026-12-21-ace-ru-cover-noised-start.md`
  and `exp_output/final_v3/report.md`. Copied the RU spike scripts (`run_cover.py`, `score.py`, `cells.py`,
  `picks.py`, `make_guides.py`) and probes (`line_melody.py`, `note_register.py`, `guide_leak.py`, `endings.py`).
  Changes: run_cover.py port 8231 and ComfyUI input subfolder `ace_en_cover`; picks.py song patterns (EN); probe
  import path. Nothing else.
- **Guides.** `v3_en_c1_full` and `v3b_en_r1f_full` (make_guides.py `orig`, no crop: the final_v3 E4 guides with the
  breath-free score MIDI). Piano guides `v3_en_c1_acc-build` and `v3b_en_r1f_acc-build` (render_guides.py
  `--acc build`). The main piano guide has a 1-bar intro (first note 3.86 s, against 7.5 s); the alt one is unchanged
  (4.09 s). All four have vocal median E4 (64).
- **ComfyUI** on :8231 (`systemd-run --user --scope -p MemoryMax=32G --unit=ace-en-cover-comfy`, `--cache-none`,
  output to `audio/`).
- **Round 1 made** (`scripts/sweep_en1.sh`): K=2, plain lyrics, capA_dry, cs 1.0, seeds 1-8, both songs x
  {steady E4 guide, piano E4 guide}: 32 takes, 5 s each. Scoring with the harness v1.4.
- **Baseline.** final_v3 has 4 takes per song with the same settings and K=0 (E4 guide, capA_dry, plain, cs 1.0);
  they are re-scored against the breath-free score MIDI as `f3base_*` (`results/batch_f3base.csv`) so that kappa is
  comparable. No new baseline takes.
- **Round 1 result (K=2, medians of 8).** Main song: steady guide kappa 0.818, recall 0.946, 0 skipped lines in all 8,
  ringing 13.6 dB; piano guide kappa 0.860, recall 0.952, 0 skipped, ringing 14.0 dB, first vocal 3.85 s. Melody and
  words are fixed; ringing still fails the 12 dB gate. Alt song: steady guide kappa 0.847, recall 0.946, skipped
  lines 3,0,0,0,1,0,0,1, ringing 12.2 dB; piano guide kappa 0.855 but recall 0.838 and skipped 7,4,0,0,8,0,4,6,
  ringing 10.8 dB.
- **Round 2 made** (`scripts/sweep_en2.sh`): K=1 and K=3, main song, seeds 1-4, both guides (16 takes), because K=2
  leaves the main song's ringing over the gate.
- **Baseline re-scored** (final_v3 E4 takes, K=0, breath-free MIDI, 4 each): main kappa 0.464 (0.36-0.57), recall
  0.905, 0 skipped, ringing 14.1 dB, f0 66.0; alt kappa 0.597 (0.52-0.67), recall 0.801, skipped 4,0,0,4, ringing
  13.8 dB. (final_v3 quoted 0.31 / 0.39 against the score MIDI with breath notes.)
- **Round 3 made (extra):** K=2 on the G4 guide `v3_en_c1f_t67_full`, main song, seeds 1-4 (`scripts/sweep_en3.sh`).
  Reason: K=2 on E4 keeps the voice at E4 (f0 63.9) and rings 13.6-14.0 dB in every take; G4 guides rang ~10 dB in
  final_v3 but lost opening lines, which the noised start may fix.
- Helper `scripts/cells_en.py`: cells.py plus start level, gap, failed gates by name.
- **Round 2 + 3 result (main song).** E4 steady: K=1 kappa 0.752 / ring 13.4; K=2 0.818 / 13.6; K=3 0.843 / 12.6
  (all 4 fail ringing). E4 piano: K=1 0.885 / 15.2; K=2 0.860 / 14.0; K=3 0.871 / 13.8. No K brings E4 under the
  12 dB gate. **G4 guide, K=2** (4 seeds): kappa 0.798, recall 0.94, 0 skipped lines in all 4, ringing 10.1 dB, f0
  66.9; fails only start level (-5.2 dB) and buzz, both provisional. The noised start removes the G4 guide's lost
  opening lines.
- **Round 4 made (extra, `scripts/sweep_en4.sh`):** G4 K=2 main seeds 5-8; alt song on its G4 guide
  (`v3b_en_r1f_t67_full`) K=2 seeds 1-8.
- **Round 4 result.** Main G4 K=2, 8 seeds: kappa 0.831 (0.78-0.87), recall 0.927, skipped 0 in 7 of 8 (seed 5
  misses one chorus line), ringing 9.8 dB (max 11.8), f0 66.9; fails start level in all 8 (-5.3 dB median) and buzz
  in 7 (both provisional). No validated gate fails in any of the 8. Alt G4 K=2, 8 seeds: kappa 0.784, recall 0.915,
  ringing 15.6 dB (all 8 fail), skipped lines in 7 of 8: worse than the alt E4 guide, as in final_v3.
- **Picks ranking** (`scripts/picks.py`, `results/picks.json`): main = G4 K=2 seeds 8, 2, 7; alt = E4 steady K=2
  seeds 3 and 7 (the only alt takes with no validated gate failed and no skipped line), then piano seed 3.
- Alt E4 steady K=2: the only skipped lines are the 1-bar hook "Umka, I'm here" (seeds 1, 5, 8). Alt piano K=2 also
  skips bridge lines 17-21 in seeds 1, 2, 5, 7.
- Probes running: line_melody on all K=2 takes (`probes/k2_rows.csv` -> `plots/k2/`), note_register
  (`probes/register_rows.csv` -> `results/note_register.json`).
- **Probes done.** Register (`results/note_register.json`): K=2 hits low notes 0.81-0.98 (baseline 0.15-0.50). Line
  melody (`plots/k2/`, `results/line_summary.md`): the alt hook lines Whisper flags as skipped are fully voiced and
  mostly on tune (probably ASR misses, unconfirmed). Alt piano seeds 1, 2, 5 and 7 lose bridge words. Copy check
  (`results/leak_table.md`): K=2 mix similarity is 0.83-0.85 against 0.80 at K=0. The vocal timbre does not move
  toward Awata, except on the alt piano guide (MFCC distance 31.4 against 37.5).
- **MP3s** of 6 picks in `exp_output/music_symbolic/finals/mp3_en_fix/` (320k, metadata stripped).
- **ComfyUI stopped** (unit ace-en-cover-comfy). GPU time used: about 7 min of ACE generation (64 takes at 5 s each
  plus loading), about 40 min of harness and about 30 min of probes.
- **Report written** (`report.md`). Recommendation: K=2, cs 1.0, capA_dry, plain; main EN on the G4 guide, alt EN on
  the E4 steady guide.
