---
status: live
topic: music-generation
---

# Composer fundamentals: score changes

This document records every change to the style-regression snapshot (`tests/music_spec/snapshots/style_regression_*.json`)
made while building the composer fundamentals (spec `docs/superpowers/specs/2026-12-21-composer-fundamentals-design.md`,
plan `docs/superpowers/plans/2026-12-21-composer-fundamentals.md`). The snapshot test stays strict: a commit that rewrites
the snapshot adds here the `style_regression --diff` output and one justification line per changed entry. Test changes
(an existing assertion moved to a new API with the same expected outcome) are listed separately from score changes.

Expected changes (spec *Testing*), so surprises stand out:

- G3 numbers can only rise (the in-context set grows).
- The cadence score rises where a draft ends on a held tonic or a Picardy third.
- No stage verdict of a v3 "f" set or an electro-swing set changes.
- The plan-stage counts of the pre-fix v3 sets stay as recorded.

## Spec amendments

- `meter.felt` keeps `weight_at -> float` instead of the spec's `metre_at -> Fraction`, compatible with
  `Spec.felt_onsets` and `align`.
- `Chord.triad` stays computed from the chord's intervals: the spec's "computed from the reading" needs a key the chord
  does not carry.
- `Metre` keeps the legacy rule (today's `Spec.metric_weight` / `beat_length`) for ungrouped meters; the tracked yue2
  drafts use `1/4`, `3/8`, `5/8`, `7/8` and `9/8` bars and must score byte-identically.
- The music21 rank check is strict only where the group rule allows it (the five old meters, `3+2/4`, `2+3/4`) and
  *no inversion* elsewhere (`2+2+3/8`, `3+2+2/8`, `2+2+2+3/8`, `4+3/4`, the triplet grid): the spec's own group rule
  gives the first group start after the downbeat 0.75 where music21 ties all group starts (pre-flight probes q3/q4).
- The rhythm score keeps today's syncopation count (Task 20).

## Guard additions

`style_regression.ARTIFACT_ROOTS` gained `exp_output/electro_swing/acceptance/staged` and the draft roots gained
`exp_output/electro_swing/acceptance/drafts`, with no theory code change. `--diff` before the rewrite
(`exp_output/composer_fundamentals_build/task01_diff.txt`): 6 entries added, 0 changed, 0 removed.

- validators: `es_en_a1`, `es_en_a2`, `es_ru_a1` staged sets added; every stage is `[]` (the d3 baseline).
- drafts: `es_en_a1.abc`, `es_en_a2.abc`, `es_ru_a1.abc` added; each has `"pass": true`.

## Harmony slice

(Filled by Tasks 8–17.)
