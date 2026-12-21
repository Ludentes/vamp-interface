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

### Task 8: cadences on harmonic arrival

Cadences became patterns over `harmony` readings; `validate_harmony` tests the declared cadence with
`Cadence.matches` on `Progression.arrival` (repeated chords merged). No stage verdict changed on any snapshot set
(validators part identical). `--diff` (`exp_output/composer_fundamentals_build/task08_diff.txt`):

```
drafts data/song_spec/drafts/telemelody/en_T1.abc score_spec means harmony: 0.7661 -> 0.8036
drafts data/song_spec/drafts/telemelody/en_T1.abc score_spec scores harmony cadence: 0.6 -> 0.75
drafts data/song_spec/drafts/telemelody/en_T2.abc score_spec means harmony: 0.7583 -> 0.7958
drafts data/song_spec/drafts/telemelody/en_T2.abc score_spec scores harmony cadence: 0.6 -> 0.75
drafts data/song_spec/drafts/telemelody/en_T3.abc score_spec means harmony: 0.7306 -> 0.7681
drafts data/song_spec/drafts/telemelody/en_T3.abc score_spec scores harmony cadence: 0.6 -> 0.75
drafts data/song_spec/drafts/yue2/en_s7.abc score_spec means harmony: 0.8524 -> 0.8899
drafts data/song_spec/drafts/yue2/en_s7.abc score_spec scores harmony cadence: 0.7 -> 0.85
drafts data/song_spec/drafts/yue2/ru_s4.abc score_spec means harmony: 0.8599 -> 0.8974
drafts data/song_spec/drafts/yue2/ru_s4.abc score_spec scores harmony cadence: 0.6 -> 0.75
```

One line per changed entry:

- `telemelody/en_T1.abc` cadence 0.6 -> 0.75 (and its harmony mean): the last section ends `Bb7 Eb | Eb`; the held tonic now reads V7–I (was I–I, no approach credit).
- `telemelody/en_T2.abc` cadence 0.6 -> 0.75 (and mean): the same held-tonic ending `Bb7 Eb | Eb`.
- `telemelody/en_T3.abc` cadence 0.6 -> 0.75 (and mean): the same held-tonic ending `Bb7 Eb | Eb`.
- `yue2/en_s7.abc` cadence 0.7 -> 0.85 (and mean): the last section holds `Dm` for six chords after `A7`; read on arrival it is V7–i.
- `yue2/ru_s4.abc` cadence 0.6 -> 0.75 (and mean): the last section ends `D | Gm | Gm`; the held tonic reads V–i.

Score rule kept from today: the +0.3 approach credit goes to an approach that matches any of the style's cadences
arriving on the tonic (PAC, IAC, PC), not only the closing PAC: today's score credited an approach from V or IV, and
crediting only the PAC would have lowered six drafts that end IV–I (kimi `en_B`, `en_C`, `ru_A`; yue2 `en_s3`,
`en_s8`, `en_s10`), against the expected-changes rule. Common practice's dominant is the chord on degree 5 (pattern
`{function: D, degree: 5}`), electro's a dominant seventh of kind diatonic, tritone_sub or backdoor, so a common-practice
`Db7 C` is still no PAC (today's roles). Electro-swing gained its first `chord_menu` entry, `I7` (F10).

Test changes (`tests/music_spec/test_electro_brief.py` is new, holding the electro brief captured before the change):

- `tests/music_spec/test_scorer.py::test_chord_rotation_lowers_harmony`: one rotation of Silent Night's chords ends
  `G7 C | C`, a held tonic, which now reads V7–I and keeps cadence 1.0 (it scored 0.7 as `C C` before). The test now
  pins that equality and checks the cadence falls after two rotations (ending on G7); the chord-tone-fit assertion
  is unchanged.

### Task 10

`python -m scripts.music_spec.style_regression --diff`: no differences (no committed draft changes key).

G0's key text changed from "N key change(s): the scorer assumes one key" to `spec.key_problems`: a sidecar key whose
signature differs from the ABC, a key change inside a lyric line, or one that is neither at a section start nor at a
line start after a pivot chord.

Test changes:

- `tests/music_spec/test_scorer.py::test_g0_rejects_key_change`: the old fixture's `K:G` lands at a line start after a
  `C` chord, a pivot in both C and G, so it now passes G0. The test now checks both sides: the same splice to `K:Gb`
  (C is no chord of Gb) fails with the pivot text, and `K:G` passes.
