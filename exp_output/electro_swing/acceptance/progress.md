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
