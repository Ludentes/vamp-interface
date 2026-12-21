# Electro-swing acceptance run: progress

One entry per milestone, appended as each lands. Plan: `docs/superpowers/plans/2026-12-21-electro-swing-acceptance-run.md`.

## Setup (2026-12-21)

- Baseline: `style_regression` identical before any run.
- Compose script `scripts/compose.sh` (in this folder): `--style electro_swing`, `--rounds 4`, v3 lyrics, a song description with no people named, idea "About 122 bpm". Drafts go to `drafts/` here, not `data/song_spec/drafts/`, so the regression snapshot (which reads every tracked draft there) is untouched.

## EN attempt 1: es_en_a1 passes (2026-12-21)

- Composer: plan 2 rounds, harmony 1, skeleton 3, rhythm 2, surface (see `staged/es_en_a1/log.json`). Gm, 4/4, 122 bpm, 48 bars (2 per line), 94.4 s.
- `scripts/check_draft.py es_en_a1`: every stage validator 0 violations; score_spec all gates pass including G6_pushes (16 of 92 stressed syllables pushed, 17 %, cap 30 %); phrase_check 0 findings. Means text 1.00, melody 0.96, rhythm 0.60, harmony 0.86.
- Push probe (`logs/check_es_en_a1.json`): all 16 pushes are in the verses, an eighth early onto beat 1 or beat 3 (onset bar:4.5 -> next bar:1, bar:2.5 -> bar:3), each held over the beat and judged against the felt chord.
- es_en_a2 started in parallel (same settings) for a choice; RU es_ru_a1 started with `--reuse staged/es_en_a1/artifacts.json` (one melody for both languages, as in final_v3).

## EN attempt 2 and RU attempt 1 (2026-12-21)

- es_en_a2 (Cm, 122 bpm) also passes everything: means text 0.95, melody 0.93, rhythm 0.90, harmony 0.94; pushes 20 of 92 (22 %). score_spec `select` over the two EN drafts picks es_en_a1 (`logs/select_en.json`: text and melody bands keep only a1). No third EN attempt: two passing drafts and the selection rule already decide.
- es_ru_a1 (`--reuse` es_en_a1): plan, harmony, skeleton and surface reused as-is, rhythm repaired once (6 violations on reuse, 0 after one round). Every validator 0, every gate passes; pushes 12 of 81 (15 %); means text 1.00, melody 0.96, rhythm 0.74, harmony 0.87. Shared with EN (`scripts/shared_melody.py`): same plan and harmony, same pitches on 24/24 lines, same rhythm on 18/24.

## Score-side builds and push probe (2026-12-21)

- `build.py --tempo flat --to tempo` on both drafts (CPU, CUDA hidden) into `builds/<name>/` (MIDI and MusicXML git-ignored; logs kept). Electro texture, no pedal, perform copied, flat 122 bpm; 2-bar intro and outro, 52 bars, 102.3 s. Default tessitura transposes -3 (Gm -> Em, vocal A3-A4); the render stage may override `--tessitura` with the guide-fix settings.
- `probes/push_landing.py`: every pushed syllable found in the built vocal (EN 16/16, RU 12/12), each starts 246 ms (an eighth) before its beat, is held over the beat with nothing before it, has a kick on the felt beat and a stab at its onset. All pushes are in the verses.
- Regression snapshot identical after the runs; suite 515 passed (514 at start; the extra test came from another agent's commit 197ae2b).

## Render stage setup (2026-12-21)

- Tessitura: the brief asked for the melody floor at or above F#4 without exceeding the v3 finals' range (top C5, MIDI 72). The drafts span an octave (60-72 untransposed), so both cannot hold: floor F#4 would put the top at F#5. Chosen: `--tessitura 67` (the v3 finals' `_t67` rule, median G4, the height ACE holds this voice at), which gives transpose 0: Gm as composed, vocal C4-C5 (60-72), median G4. Top equals the v3 finals' highest guide (t67 builds, 58-72 / 60-72).
- Guide builds (`scripts/build_guide.sh`, copied from guide_pitch_p1 build_arm + build_vib_arm): from `score`, flat tempo, voice config with the pitch model, vibrato added after the pitch load, `guide.py --acc electro`. EN `es_en_a1_t67_pexp100vib` (pexp 100 + vibrato); RU `es_ru_a1_t67_pexp60fixvib` (pexp 60, pitch_vowels ru/x ru/y, + vibrato; RU listening verdict since confirmed: baseline "very synthetic", pexp60fix "ok-ish", pexp60fixvib "decent"). Configs copied as `scripts/cfg_en_pexp100.json`, `scripts/cfg_ru_pexp60fix.json`.
- Own ComfyUI on port 8243 (systemd-run --user --scope MemoryMax=32G, unit es-accept-comfy, --cache-none, output to `audio/`). Driver `scripts/run_cover.py` (guide_pitch_p1 copy, port 8243, plus a `--plain` text2music mode with the guide's bpm/seconds/keyscale, LM codes on).

## Timing spike takes (2026-12-21)

- `scripts/spike_takes.sh`, EN seeds 1-4: spike1_plain_en (plain ACE, electro_swing caption), spike2_straight_en (K=2 cover of the straight guide), spike3_swing15_en (K=2 cover of `scripts/retime_swing.py`'s throwaway retime: phase vocoder, beat-phase warp so offbeat eighths land at 0.6 of the beat, score MIDI warped the same way).
- `probes/timing_probe.py` (swing ratio from onset-strength peaks between tracked beats, on mix / separated accompaniment / separated vocal; push landing = strongest vocal onset in [push-120 ms, beat+100 ms] after one global lag to the guide, kept if within 80 ms of the push onset; on-beat syllables as controls). Output `probes/out/timing_spike_en.json`.
- Probe check on the guides: straight guide swing 0.93 mix, swung guide exactly 1.50 on all three signals; pushes kept 0.94 / 0.88 on the guides themselves.

## Guide probes (2026-12-21)

- `scripts/guide_probes.sh`; results in `results/guide_*`. Tempo 121.6 bpm tracked (target 122); drums exactly -6.0 dB under the vocal over the sung region (`probes/drums_level.py`, reconstruction matches the saved guide to 1.5e-5), accompaniment -7.2 to -8.0 dB.
- Pitch motion: EN pexp100vib 19.8 c in-note, 26 % of held notes vibrating; RU pexp60fixvib 14.8 c, 28 %.
- Note fidelity (within 15 c): EN 0.868, RU 0.913 (P1's 0.95 guide gate fails on this melody; p95 30 c / 21 c). Note hits (50 c, take_note_hits on the guide audio): EN 0.984, RU 0.978.
- Harness on the guides: kappa EN 0.517, RU 0.559, with DTW chance 0.50-0.51 (narrow, repetitive melody: an octave, many repeated notes). So the plan's kappa >= 0.5 bar sits at the guide's own kappa on this song; note hits carry the melody verdict.
- Pushes on the guides: EN 15/16 land within 80 ms of the push onset (median 256 ms before the beat), RU 10/12.

## Timing spike verdict (2026-12-21)

- Arm 1, plain ACE + electro_swing caption: straight (swing ratio 0.98-1.07 on the mix), our melody gone (kappa ~0, recall 0.12-0.36). The caption alone does not swing.
- Arm 2, K=2 cover of the straight guide: straight (1.00-1.05), pushes kept 0.38-0.94 (median 0.81); kappa 0.19-0.29, note hits 0.66-0.78, recall 0.44-0.81.
- Arm 3, K=2 cover of the throwaway phase-vocoder retime: swings (1.36-1.63), pushes kept 0.75-1.0, but the retime damaged the vocal (the guide's own note hits 0.50, voiced 0.79), covers' note hits 0.05-0.51. Not usable as a guide.
- Arm 3b (added): score-level swing, `scripts/swing_tempo.py` (alternating eighth tempos, beats unchanged, OpenUtau and the bass/stab piano render swung natively; `scripts/guide_swing.py` fixes guide.py's flat-time breath filter). K=2 covers swing 1.55-1.74, pushes kept 0.81-1.0 (median 0.91), recall 0.90-0.95, kappa 0.33-0.39, note hits 0.70-0.76.
- Ruling: ACE copies the guide's timing and does not swing from the caption, so swing is rendered into the guide, at score level. Covers use the score-swung guides (EN es_en_a1_t67_sw15_pexp100vib, RU es_ru_a1_t67_sw15_pexp60fixvib).
- Diagnostic cells on the straight guide (`scripts/diag_takes.sh`): capA_dry caption at K=2 is no better (note hits 0.68-0.79), so the caption is not why K=2 loses notes; K=3 holds the melody (note hits 0.89-0.94, kappa 0.40-0.52, recall 0.86-0.94, ringing 7-8 dB). Covers therefore run at the plan's K=2 and also at K=3; the guide-copy probe decides whether K=3 copies the guide voice.

## 2026-12-21: covers scored, picks, twin, delivery

- Timing probe fixed (swung score MIDI unwarped before the window checks). Pushes kept on covers are EN 0.75 to 1.0
  and RU 0.58 to 0.83; plain ACE is 0 to 0.5. The picks are in `results/picks.md`.
- MP3 set in `finals/mp3_electro_swing/` (EN/RU 1 to 3 plus plain). README written.
- No-push twin: `build_nopush.py` holds the previous note on word-internal pushes. The accompaniment is computed on the
  pushed song, because the stab voicing depends on the melody (the first twin had 4 more stab notes). Verified with
  `verify_twin.py`: 0 pushes left, only the pushed syllables plus the held notes differ.
- Twin covers for the top 4 per language, same cell and seed, scored (`results/twin_vs_pushed.md`).
- 8 blind A/B trials, pushed take on side A 4 times and side B 4 times, in `weak_beat_ab/`. The key is in
  `results/weak_beat_ab_key.md`.
- ComfyUI on 8243 (`es-accept-comfy` scope) stopped.
- Superseded, kept for the record: `results/timing_covers_{en,ru}.txt` and `probes/out/timing_covers_{en,ru}.json` are from before the probe fix (push-kept invalid, 0.0). Use `timing_cov_plain_spike1_plain_*`.
