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
