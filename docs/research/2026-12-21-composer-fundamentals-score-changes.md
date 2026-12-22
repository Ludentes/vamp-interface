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

### Task 11

`python -m scripts.music_spec.style_regression --diff` (saved as
`exp_output/composer_fundamentals_build/task11_diff.txt`): 85 lines, every one the new held-out key
`scores.harmony.outer_parallels` appearing on a draft. No G3 share, `chord_tone_fit`, cadence, `key_drift`, mean or
verdict changed: the committed drafts sing no applied-chord tone off the key on a strong beat, and every draft is
major or minor. `HELD_OUT` now lists `outer_parallels`, and `means` skip held-out keys, so every harmony mean is as
before.

```
drafts data/song_spec/drafts/claude/en_A.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.1304
drafts data/song_spec/drafts/claude/en_B.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.1154
drafts data/song_spec/drafts/claude/en_C.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.125
drafts data/song_spec/drafts/claude/ru_A.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0909
drafts data/song_spec/drafts/claude/ru_B.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.2857
drafts data/song_spec/drafts/claude/ru_C.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.1667
drafts data/song_spec/drafts/kimi/en_A.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.2857
drafts data/song_spec/drafts/kimi/en_B.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.36
drafts data/song_spec/drafts/kimi/en_C.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.5172
drafts data/song_spec/drafts/kimi/ru_A.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.25
drafts data/song_spec/drafts/kimi/ru_B.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0667
drafts data/song_spec/drafts/kimi/ru_C.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0625
drafts data/song_spec/drafts/staged/en_S1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/staged/en_S2.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.2069
drafts data/song_spec/drafts/staged/ru_S1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.4615
drafts data/song_spec/drafts/staged/ru_S2.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.2963
drafts data/song_spec/drafts/staged/ru_S3.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/telemelody/en_T1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/telemelody/en_T2.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.25
drafts data/song_spec/drafts/telemelody/en_T3.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/telemelody/ru_T1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.125
drafts data/song_spec/drafts/telemelody/ru_T1g.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.25
drafts data/song_spec/drafts/telemelody/ru_T2.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/telemelody/ru_T2g.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/telemelody/ru_T3.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.625
drafts data/song_spec/drafts/telemelody/ru_T3g.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.25
drafts data/song_spec/drafts/umka_v2/en_S2.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.2069
drafts data/song_spec/drafts/umka_v2/en_s5.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/umka_v2/ru_S3.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/umka_v2/ru_s5.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/umka_v3/v3_en_c1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0137
drafts data/song_spec/drafts/umka_v3/v3_en_c1f.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0137
drafts data/song_spec/drafts/umka_v3/v3_en_c2.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0238
drafts data/song_spec/drafts/umka_v3/v3_en_c2f.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/umka_v3/v3_en_c3.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0411
drafts data/song_spec/drafts/umka_v3/v3_en_c3f.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0411
drafts data/song_spec/drafts/umka_v3/v3_ru_c1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/umka_v3/v3_ru_c1f.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/umka_v3/v3_ru_s1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0137
drafts data/song_spec/drafts/umka_v3/v3_ru_s2.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/umka_v3b/v3b_en_c2.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0638
drafts data/song_spec/drafts/umka_v3b/v3b_en_c2f.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0638
drafts data/song_spec/drafts/umka_v3b/v3b_en_c3.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0676
drafts data/song_spec/drafts/umka_v3b/v3b_en_r1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.1379
drafts data/song_spec/drafts/umka_v3b/v3b_en_r1f.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.1379
drafts data/song_spec/drafts/umka_v3b/v3b_en_s1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0638
drafts data/song_spec/drafts/umka_v3b/v3b_ru_c1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.1034
drafts data/song_spec/drafts/umka_v3b/v3b_ru_c1f.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.1034
drafts data/song_spec/drafts/umka_v3b/v3b_ru_r1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0816
drafts data/song_spec/drafts/umka_v3b/v3b_ru_r1f.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0816
drafts data/song_spec/drafts/yue2/en_s1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/en_s10.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.1053
drafts data/song_spec/drafts/yue2/en_s11.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0909
drafts data/song_spec/drafts/yue2/en_s12.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.2083
drafts data/song_spec/drafts/yue2/en_s13.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/en_s14.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.2
drafts data/song_spec/drafts/yue2/en_s15.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/en_s16.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0333
drafts data/song_spec/drafts/yue2/en_s2.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/en_s3.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.1333
drafts data/song_spec/drafts/yue2/en_s4.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0476
drafts data/song_spec/drafts/yue2/en_s5.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/en_s6.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.1333
drafts data/song_spec/drafts/yue2/en_s7.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.1111
drafts data/song_spec/drafts/yue2/en_s8.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/en_s9.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/ru_s1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/ru_s10.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0667
drafts data/song_spec/drafts/yue2/ru_s11.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/ru_s12.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0526
drafts data/song_spec/drafts/yue2/ru_s13.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.05
drafts data/song_spec/drafts/yue2/ru_s14.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0385
drafts data/song_spec/drafts/yue2/ru_s15.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0667
drafts data/song_spec/drafts/yue2/ru_s16.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.05
drafts data/song_spec/drafts/yue2/ru_s2.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0625
drafts data/song_spec/drafts/yue2/ru_s3.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/ru_s4.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/ru_s5.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/ru_s6.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.2667
drafts data/song_spec/drafts/yue2/ru_s7.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/ru_s8.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0
drafts data/song_spec/drafts/yue2/ru_s9.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.1429
drafts exp_output/electro_swing/acceptance/drafts/es_en_a1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.3662
drafts exp_output/electro_swing/acceptance/drafts/es_en_a2.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.0923
drafts exp_output/electro_swing/acceptance/drafts/es_ru_a1.abc score_spec scores harmony outer_parallels: '<absent>' -> 0.2881
```

Per entry (each: a new held-out report key, value = parallel fifths/octaves of melody against chord bass per chord change; not in any mean):

- `data/song_spec/drafts/claude/en_A.abc` outer_parallels 0.1304: new reported key, held out.
- `data/song_spec/drafts/claude/en_B.abc` outer_parallels 0.1154: new reported key, held out.
- `data/song_spec/drafts/claude/en_C.abc` outer_parallels 0.125: new reported key, held out.
- `data/song_spec/drafts/claude/ru_A.abc` outer_parallels 0.0909: new reported key, held out.
- `data/song_spec/drafts/claude/ru_B.abc` outer_parallels 0.2857: new reported key, held out.
- `data/song_spec/drafts/claude/ru_C.abc` outer_parallels 0.1667: new reported key, held out.
- `data/song_spec/drafts/kimi/en_A.abc` outer_parallels 0.2857: new reported key, held out.
- `data/song_spec/drafts/kimi/en_B.abc` outer_parallels 0.36: new reported key, held out.
- `data/song_spec/drafts/kimi/en_C.abc` outer_parallels 0.5172: new reported key, held out.
- `data/song_spec/drafts/kimi/ru_A.abc` outer_parallels 0.25: new reported key, held out.
- `data/song_spec/drafts/kimi/ru_B.abc` outer_parallels 0.0667: new reported key, held out.
- `data/song_spec/drafts/kimi/ru_C.abc` outer_parallels 0.0625: new reported key, held out.
- `data/song_spec/drafts/staged/en_S1.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/staged/en_S2.abc` outer_parallels 0.2069: new reported key, held out.
- `data/song_spec/drafts/staged/ru_S1.abc` outer_parallels 0.4615: new reported key, held out.
- `data/song_spec/drafts/staged/ru_S2.abc` outer_parallels 0.2963: new reported key, held out.
- `data/song_spec/drafts/staged/ru_S3.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/telemelody/en_T1.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/telemelody/en_T2.abc` outer_parallels 0.25: new reported key, held out.
- `data/song_spec/drafts/telemelody/en_T3.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/telemelody/ru_T1.abc` outer_parallels 0.125: new reported key, held out.
- `data/song_spec/drafts/telemelody/ru_T1g.abc` outer_parallels 0.25: new reported key, held out.
- `data/song_spec/drafts/telemelody/ru_T2.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/telemelody/ru_T2g.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/telemelody/ru_T3.abc` outer_parallels 0.625: new reported key, held out.
- `data/song_spec/drafts/telemelody/ru_T3g.abc` outer_parallels 0.25: new reported key, held out.
- `data/song_spec/drafts/umka_v2/en_S2.abc` outer_parallels 0.2069: new reported key, held out.
- `data/song_spec/drafts/umka_v2/en_s5.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/umka_v2/ru_S3.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/umka_v2/ru_s5.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/umka_v3/v3_en_c1.abc` outer_parallels 0.0137: new reported key, held out.
- `data/song_spec/drafts/umka_v3/v3_en_c1f.abc` outer_parallels 0.0137: new reported key, held out.
- `data/song_spec/drafts/umka_v3/v3_en_c2.abc` outer_parallels 0.0238: new reported key, held out.
- `data/song_spec/drafts/umka_v3/v3_en_c2f.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/umka_v3/v3_en_c3.abc` outer_parallels 0.0411: new reported key, held out.
- `data/song_spec/drafts/umka_v3/v3_en_c3f.abc` outer_parallels 0.0411: new reported key, held out.
- `data/song_spec/drafts/umka_v3/v3_ru_c1.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/umka_v3/v3_ru_c1f.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/umka_v3/v3_ru_s1.abc` outer_parallels 0.0137: new reported key, held out.
- `data/song_spec/drafts/umka_v3/v3_ru_s2.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/umka_v3b/v3b_en_c2.abc` outer_parallels 0.0638: new reported key, held out.
- `data/song_spec/drafts/umka_v3b/v3b_en_c2f.abc` outer_parallels 0.0638: new reported key, held out.
- `data/song_spec/drafts/umka_v3b/v3b_en_c3.abc` outer_parallels 0.0676: new reported key, held out.
- `data/song_spec/drafts/umka_v3b/v3b_en_r1.abc` outer_parallels 0.1379: new reported key, held out.
- `data/song_spec/drafts/umka_v3b/v3b_en_r1f.abc` outer_parallels 0.1379: new reported key, held out.
- `data/song_spec/drafts/umka_v3b/v3b_en_s1.abc` outer_parallels 0.0638: new reported key, held out.
- `data/song_spec/drafts/umka_v3b/v3b_ru_c1.abc` outer_parallels 0.1034: new reported key, held out.
- `data/song_spec/drafts/umka_v3b/v3b_ru_c1f.abc` outer_parallels 0.1034: new reported key, held out.
- `data/song_spec/drafts/umka_v3b/v3b_ru_r1.abc` outer_parallels 0.0816: new reported key, held out.
- `data/song_spec/drafts/umka_v3b/v3b_ru_r1f.abc` outer_parallels 0.0816: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s1.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s10.abc` outer_parallels 0.1053: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s11.abc` outer_parallels 0.0909: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s12.abc` outer_parallels 0.2083: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s13.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s14.abc` outer_parallels 0.2: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s15.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s16.abc` outer_parallels 0.0333: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s2.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s3.abc` outer_parallels 0.1333: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s4.abc` outer_parallels 0.0476: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s5.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s6.abc` outer_parallels 0.1333: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s7.abc` outer_parallels 0.1111: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s8.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/en_s9.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s1.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s10.abc` outer_parallels 0.0667: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s11.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s12.abc` outer_parallels 0.0526: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s13.abc` outer_parallels 0.05: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s14.abc` outer_parallels 0.0385: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s15.abc` outer_parallels 0.0667: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s16.abc` outer_parallels 0.05: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s2.abc` outer_parallels 0.0625: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s3.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s4.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s5.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s6.abc` outer_parallels 0.2667: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s7.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s8.abc` outer_parallels 0.0: new reported key, held out.
- `data/song_spec/drafts/yue2/ru_s9.abc` outer_parallels 0.1429: new reported key, held out.
- `exp_output/electro_swing/acceptance/drafts/es_en_a1.abc` outer_parallels 0.3662: new reported key, held out.
- `exp_output/electro_swing/acceptance/drafts/es_en_a2.abc` outer_parallels 0.0923: new reported key, held out.
- `exp_output/electro_swing/acceptance/drafts/es_ru_a1.abc` outer_parallels 0.2881: new reported key, held out.

Test changes:

- `tests/music_spec/test_scorer.py::test_phrase_check_review_regressions`: `Song("off", 0, False, …)` and
  `Song("j", 0, False, …)` become `Song("off", parse_key("C"), …)` and `Song("j", parse_key("C"), …)`
  (`phrase_check.Song` now carries a `KeySpec`); same expectations.

### Task 12

No scorer output changes (the renderer is not in the snapshot). The ten committed v3 builds
(`exp_output/final_v3/builds/*/logs/score.json`) rebuild with the same `form.key` and the same chord names
(`tests/music_symbolic/test_keys_render.py::test_v3_build_keys_unchanged`).

One spelling differs from the old `FLAT_KEYS` rule: a major key six semitones from C is now F# (music21's letter on
the six-accidental tie, `KeySpec.transposed`), where the old table chose Gb. No committed build lands there.

Test changes:

- `tests/music_symbolic/test_symbolic.py::test_transpose_key_and_chord_spelling`: moved to the `KeySpec` API
  (`str(transpose_key(parse_key("Am"), -7)) == "Dm"`, `transpose_chord(c, -7, parse_key("Dm"), 0.0)`,
  `transpose_chord(c, -5, parse_key("C"), 8.0)`); same expected chords (F5).

### Task 13

`python -m scripts.music_spec.style_regression --diff`: no differences. No stage verdict or message of any artifact
set changed (the "f" sets, the pre-fix v3 sets and the electro sets read as before), and the drafts and feasibility
grid are unchanged.

Message wording: an unprepared non-chord tone keeps today's text ("a note outside the chord must be reached or left
by step"); the leading-tone and seventh messages keep theirs. New messages appear only for devices the old code did
not know: an unconfirmed applied chord (`unconfirmed_message`), a non-cadential second inversion (common practice),
and the tendencies "the augmented sixth resolves outward", "b6 falls to 5", "b2 falls to the leading tone", "the
third of V7/x rises to x" (each with "(by step)"). None fires on a committed artifact.

Test changes:

- `tests/music_spec/test_styles.py::test_common_practice_defaults_reproduce_the_old_constants`:
  `not cp.role_needs_quality` becomes `not cp.dominant_needs_seventh` (the field is renamed and narrowed to its
  remaining use).
- `tests/music_spec/test_styles.py::test_extensions_by_chord_quality`: `Style.chord_tones` assertions become the
  same sets through `harmony.note_role` (helper `tones`); same expected sets.
- `tests/music_spec/test_electro_review.py::es_like`: `role_needs_quality=False` becomes
  `dominant_needs_seventh=False`.
- `tests/music_spec/test_electro_review.py::test_half_diminished_extensions_from_the_research_table`: through
  `note_role`; same sets.
- `tests/music_spec/test_electro_swing.py::test_tritone_sub_is_a_dominant_only_in_electro_swing`: `Style.role`
  becomes readings: electro's Db7 reads `tritone_sub`/D and Bb7 `backdoor`/D (chord_menu `bII7`, `bVII7`), electro's
  G triad is not D (`dominant_needs_seventh`), common practice's G is D and its lone Db7 is not.
- `tests/music_spec/test_electro_swing.py::test_ii_is_predominant_only_as_m7_half_diminished_or_minor`: the ii reads
  S as Dm7, Dm7b5 or Dm in both styles; D, D7 and Dmaj7 read as applied or chromatic chords in both. Changed
  expectation for common practice: these three were PD by their root before; a reading by root and quality is the
  point of the slice.
- `tests/music_spec/test_electro_swing.py::test_extensions_are_chord_tones_by_quality`: through `note_role`; same
  sets.
- `tests/music_spec/test_scorer.py::test_staged_review_regressions` (M5): the plan key accepts every
  `harmony.parse_key` form, so "A minor" and "C dorian" move from the rejected list to an accepted list; "Ebmin" and
  "Gx" stay rejected.

### Task 14 (corpus)

When in Rome subset, six Schubert songs (`tests/fixtures/when_in_rome/`, CC BY-SA 4.0; `SOURCE.md` lists the 14
fetched analyses left out for their licences). Agreement on the analyst's labelled chords: applied 26/56 = 0.464
(kind and target), mixture 26/32 = 0.812, aug6 3/10 = 0.300, all 55/98 = 0.561. `FLOOR = 0.56`. Applied is below
0.7, so the disagreeing chords are listed for the slice reviewer in
`exp_output/composer_fundamentals_build/corpus_disagreements.md`; no rule was tuned to the corpus. No scorer output
changes.

### Slice close (Task 17)

`--table --against 41308488` (the harmony slice's start) over the guard set, the 10 v3 drafts and the 3 electro
drafts:

| draft | pass | failing gates | group means | changed scores |
|---|---|---|---|---|
| v3_en_c1 | yes | none | harmony 0.88; melody 0.96; rhythm 0.77; text 1.00 | harmony.outer_parallels — → 0.01 |
| v3_en_c1f | yes | none | harmony 0.88; melody 0.96; rhythm 0.77; text 1.00 | harmony.outer_parallels — → 0.01 |
| v3_en_c2 | yes | none | harmony 0.80; melody 0.94; rhythm 0.67; text 1.00 | harmony.outer_parallels — → 0.02 |
| v3_en_c2f | yes | none | harmony 0.76; melody 0.92; rhythm 0.67; text 1.00 | harmony.outer_parallels — → 0.00 |
| v3_en_c3 | yes | none | harmony 0.93; melody 0.95; rhythm 0.64; text 1.00 | harmony.outer_parallels — → 0.04 |
| v3_en_c3f | yes | none | harmony 0.93; melody 0.95; rhythm 0.64; text 1.00 | harmony.outer_parallels — → 0.04 |
| v3_ru_c1 | yes | none | harmony 0.86; melody 0.95; rhythm 0.77; text 1.00 | harmony.outer_parallels — → 0.00 |
| v3_ru_c1f | yes | none | harmony 0.87; melody 0.96; rhythm 0.77; text 1.00 | harmony.outer_parallels — → 0.00 |
| v3_ru_s1 | yes | none | harmony 0.87; melody 0.96; rhythm 0.92; text 1.00 | harmony.outer_parallels — → 0.01 |
| v3_ru_s2 | yes | none | harmony 0.76; melody 0.92; rhythm 0.81; text 0.99 | harmony.outer_parallels — → 0.00 |
| es_en_a1 | not in snapshot → yes | — → none | harmony — → 0.86; melody — → 0.96; rhythm — → 0.60; text — → 1.00 | harmony.bass_motion — → 0.65; harmony.cadence — → 0.83; harmony.chord_tone_fit — → 0.96; harmony.harmonic_rhythm — → 1.00; harmony.outer_parallels — → 0.37; melody.chorus_recall — → 0.90; melody.conjunct — → 0.92; melody.development — → 0.99; melody.leap_recovery — → 1.00; melody.literal_repeat — → 1.00; rhythm.duration_entropy — → 0.74; rhythm.monotony — → 0.55; rhythm.syncopation — → 0.50; text.downbeat_function — → 1.00; text.line_ends — → 1.00; text.stress_fit — → 1.00 |
| es_en_a2 | not in snapshot → yes | — → none | harmony — → 0.94; melody — → 0.93; rhythm — → 0.90; text — → 0.95 | harmony.bass_motion — → 0.78; harmony.cadence — → 1.00; harmony.chord_tone_fit — → 0.99; harmony.harmonic_rhythm — → 1.00; harmony.outer_parallels — → 0.09; melody.chorus_recall — → 0.70; melody.conjunct — → 0.96; melody.development — → 0.99; melody.leap_recovery — → 1.00; melody.literal_repeat — → 1.00; rhythm.duration_entropy — → 0.91; rhythm.monotony — → 0.79; rhythm.syncopation — → 0.98; text.downbeat_function — → 1.00; text.line_ends — → 1.00; text.stress_fit — → 0.85 |
| es_ru_a1 | not in snapshot → yes | — → none | harmony — → 0.87; melody — → 0.96; rhythm — → 0.74; text — → 1.00 | harmony.bass_motion — → 0.65; harmony.cadence — → 0.83; harmony.chord_tone_fit — → 0.98; harmony.harmonic_rhythm — → 1.00; harmony.outer_parallels — → 0.29; melody.chorus_recall — → 0.90; melody.conjunct — → 0.92; melody.development — → 0.99; melody.leap_recovery — → 1.00; melody.literal_repeat — → 1.00; rhythm.duration_entropy — → 0.71; rhythm.monotony — → 0.52; rhythm.syncopation — → 1.00; text.downbeat_function — → 1.00; text.line_ends — → 1.00; text.stress_fit — → 1.00 |

The electro drafts are "not in snapshot" at the slice start because the guard set gained them in Task 1 (*Guard
additions*). `--diff --against 41308488` (`exp_output/composer_fundamentals_build/harmony_slice_diff.txt`) has 98
lines, every one justified above:

- 6 `added` (3 electro staged sets, 3 electro drafts): *Guard additions*.
- 5 `cadence` rises with the 5 matching harmony `means` rises (telemelody en_T1, en_T2, en_T3; yue2 en_s7,
  ru_s4): *Task 8*.
- 82 `outer_parallels` appearing (the other 3 sit inside the electro drafts' `added`): *Task 11*. Held out, so no
  mean moves.

Expected and found: no G3 share changed (the slice's G3 change made in-context notes count; on the guard set it
moved nothing), cadence only up, no gate or pass verdict of any v3 draft (`f` variants included) or electro set
changed, and the validators part changed only by the added electro sets. No other task of the slice changed a
snapshot entry. Corpus rate (Task 14): 55/98 = 0.561 agreement on the analyst's labelled chords, `FLOOR = 0.56`;
applied 0.464 is below 0.7 (disagreements in `corpus_disagreements.md`). MusicXML reading differences on the guard
set (Task 16): 0.

### Review fix round 1

Fixes from `.superpowers/sdd/2026-12-21-composer-fundamentals/slice-1-review.md` (Important 1–4, spec T3 and T13).
`--diff` after the fixes: **no differences** (`exp_output/composer_fundamentals_build/scratch/fix1_diff.txt`). No
committed draft or staged set holds a major seventh read through the menu, a borrowed bVI/bVII before a step up, a
restated or 6-4-delayed applied chord, an unconfirmed seventh chord a third from the previous root, an electro ii
outside m7/ø7/m, or an unprepared non-chord tone, so the snapshot does not see these rules.

Behaviour changes (tests in `test_harmony.py`, `test_theory_properties.py`, `test_electro_swing.py`,
`test_roundtrip.py`):

- A major seventh's figure is `Imaj7` (`maj65`, `maj43`, `maj42` inverted), never the dominant seventh's `I7`;
  electro `Dbmaj7` and `Bbmaj7` no longer match the `bII7` / `bVII7` menu entries.
- The deceptive applied reading spells its target from the chord's own root (a perfect fifth below) and leaves a
  major triad that the parallel minor holds to mixture: `F Db Eb F` reads `bVI bVII` mixture, as `C Ab Bb C` does.
  Applied targets are named from the written letter, so analyses agree across enharmonic keys (B, F#, C#).
- An applied chord is confirmed past restatements of itself (`D7 D7 G`) and past a six-four over its target's root
  that resolves to the target (`C D7 C/G G7 C`, `E A#dim7 E/B B7 E`).
- The mediant rule no longer takes dominant, diminished or half-diminished sevenths: `F D7 C` and `C E7 C` now
  list D7 / E7 as unconfirmed.
- Electro swing: style flag `ii_predominant_qualities = ("m7", "hdim7", "m")` restores "the ii is a predominant only
  as m7, ø7 or a minor triad" (the brief text is unchanged); `Dm6` is S in common practice, colour in electro.
- `_diatonic_function` re-raises music21 errors as `ValueError` naming the figure and key.
- The unprepared-note message names the type: `"line N, note K: an unprepared non-chord tone (leapt into and out
  of); a note outside the chord must be reached or left by step"`. Tests changed to the new text:
  `test_push_rule.py` (3), `test_electro_swing.py` (2), `test_electro_review.py` (1).

Corpus re-measured: applied 39/56 = 0.696 (was 0.464), mixture 0.812, aug6 0.300, all 68/98 = 0.694 (was 0.561);
`FLOOR = 0.69`. Remaining disagreements in `exp_output/composer_fundamentals_build/corpus_disagreements.md`.

## Meter and rhythm slice

Tasks 18–27: `scripts/music_spec/meter.py` (`Metre`, `felt_position`, syncopation), style `syncopation` and `form`
rules, grouped and odd meters, triplets, pickups and longer lines, rendering in any meter, the real time signature
through MIDI, the guide and the ACE drivers. Measured against the slice-start revision `f83a9d5e`.

`python -m scripts.music_spec.style_regression --diff --against f83a9d5e`
(`exp_output/composer_fundamentals_build/scratch/t27_diff.txt`):

```
no differences
```

No entry changed, so there are no justification lines. The five old meters reproduce the old `Spec.metric_weight`
and `beat_length` grid exactly (pinned in `tests/music_spec/test_meter.py`). The score's syncopation count keeps
today's rule (`meter.offbeat_held`); the Longuet-Higgins and Lee measure is reported only, and no style in the guard
set names a pattern, so Task 20 changes nothing either. The `--write` snapshot was not rewritten.

`python -m scripts.music_spec.style_regression --table --against f83a9d5e`
(`exp_output/composer_fundamentals_build/scratch/t27_table.md`):

| draft | pass | failing gates | group means | changed scores |
|---|---|---|---|---|
| v3_en_c1 | yes | none | harmony 0.88; melody 0.96; rhythm 0.77; text 1.00 | none |
| v3_en_c1f | yes | none | harmony 0.88; melody 0.96; rhythm 0.77; text 1.00 | none |
| v3_en_c2 | yes | none | harmony 0.80; melody 0.94; rhythm 0.67; text 1.00 | none |
| v3_en_c2f | yes | none | harmony 0.76; melody 0.92; rhythm 0.67; text 1.00 | none |
| v3_en_c3 | yes | none | harmony 0.93; melody 0.95; rhythm 0.64; text 1.00 | none |
| v3_en_c3f | yes | none | harmony 0.93; melody 0.95; rhythm 0.64; text 1.00 | none |
| v3_ru_c1 | yes | none | harmony 0.86; melody 0.95; rhythm 0.77; text 1.00 | none |
| v3_ru_c1f | yes | none | harmony 0.87; melody 0.96; rhythm 0.77; text 1.00 | none |
| v3_ru_s1 | yes | none | harmony 0.87; melody 0.96; rhythm 0.92; text 1.00 | none |
| v3_ru_s2 | yes | none | harmony 0.76; melody 0.92; rhythm 0.81; text 0.99 | none |
| es_en_a1 | yes | none | harmony 0.86; melody 0.96; rhythm 0.60; text 1.00 | none |
| es_en_a2 | yes | none | harmony 0.94; melody 0.93; rhythm 0.90; text 0.95 | none |
| es_ru_a1 | yes | none | harmony 0.87; melody 0.96; rhythm 0.74; text 1.00 | none |

A 4/4 build's MIDI bytes are unchanged: `tests/music_symbolic/test_meter_render.py` pins the sha256 of the
`v3_en_c1` score and vocal MIDI, captured from the pre-change code.

Test changes (old tests whose expectations or imports moved; no expectation loosened):

- `test_push_rule.py`, `test_electro_swing.py`, `test_electro_review.py`, `test_electro_review2.py`: the push and
  syncopation fields moved from `Style` to `Style.syncopation` (`SyncopationRules`); `felt_position` moved to
  `meter.py` and takes quarters (staged callers divide eighths by 2). Same values asserted.
- `test_styles.py`: `styles.METERS`, `weight`, `felt` and `felt_position` are gone (their code lives in `meter.py`);
  the test checks the re-export `staged.felt_position is meter.felt_position` and the default meter set.
- `test_scorer.py`: `Spec.beat_length` became `Spec.beat_at` (backed by `Metre`); same beat lengths.
- `test_meter.py`: the music21 rank and inversion tests moved to `test_theory_properties.py` (Task 26).

Slice gate: `.venv-music/bin/python -I -m pytest tests/music_spec tests/music_symbolic tests/ace_cover -q` →
**1335 passed, 117 skipped in 38.4 s** (`exp_output/composer_fundamentals_build/scratch/t27_gate.txt`).

## Style and form slice

Tasks 28 to 32 (commits fabd2c5f..e56a22bb): `Style` as data (harmonic rhythm, voice leading, modes, allowed
kinds, chord scales, texture, feel), validators that read it, form templates (`twelve_bar_aab`, `aaba_32`,
`vamp_16_aabb`), sentence and period phrase types, hypermeter, the `blues`, `jazz_standard` and
`modal_soul_jazz` profiles, and briefs that print each style's menu, cadences, template, modes and rhythm devices.
Task 33 (the partitura tension curve) is deferred and was not run.

No score changed. `style_regression --diff --against c8f97bdd` (the slice start) prints **no differences**
(`exp_output/composer_fundamentals_build/scratch/t34_diff.txt`); the guard also printed no differences after each
of Tasks 28 to 32. Every new score field is held out of the means: `sixteenth_density` and `hypermeter_fit` are
in `HELD_OUT` and reported only when the style sets a density band or a hypermeter, which no common-practice or
electro-swing draft does; the harmonic-rhythm band now comes from the style, with the same values as before. No
snapshot was rewritten.

`style_regression --table --against c8f97bdd` (`scratch/t34_table.txt`):

| draft | pass | failing gates | group means | changed scores |
|---|---|---|---|---|
| v3_en_c1 | yes | none | harmony 0.88; melody 0.96; rhythm 0.77; text 1.00 | none |
| v3_en_c1f | yes | none | harmony 0.88; melody 0.96; rhythm 0.77; text 1.00 | none |
| v3_en_c2 | yes | none | harmony 0.80; melody 0.94; rhythm 0.67; text 1.00 | none |
| v3_en_c2f | yes | none | harmony 0.76; melody 0.92; rhythm 0.67; text 1.00 | none |
| v3_en_c3 | yes | none | harmony 0.93; melody 0.95; rhythm 0.64; text 1.00 | none |
| v3_en_c3f | yes | none | harmony 0.93; melody 0.95; rhythm 0.64; text 1.00 | none |
| v3_ru_c1 | yes | none | harmony 0.86; melody 0.95; rhythm 0.77; text 1.00 | none |
| v3_ru_c1f | yes | none | harmony 0.87; melody 0.96; rhythm 0.77; text 1.00 | none |
| v3_ru_s1 | yes | none | harmony 0.87; melody 0.96; rhythm 0.92; text 1.00 | none |
| v3_ru_s2 | yes | none | harmony 0.76; melody 0.92; rhythm 0.81; text 0.99 | none |
| es_en_a1 | yes | none | harmony 0.86; melody 0.96; rhythm 0.60; text 1.00 | none |
| es_en_a2 | yes | none | harmony 0.94; melody 0.93; rhythm 0.90; text 0.95 | none |
| es_ru_a1 | yes | none | harmony 0.87; melody 0.96; rhythm 0.74; text 1.00 | none |

Test changes (old tests whose expectations or setup moved; no expectation loosened):

- `test_electro_swing.py`: `Style.leading_tone_rises` and `Style.seventh_falls` moved to
  `Style.voice_leading` (`VoiceLeading.leading_tone_rises`, `.sevenths_fall`). Same values asserted.
- `test_electro_texture.py`, `test_build_refuses_a_style_without_a_texture`: the texture is now the profile's
  `texture` field, not a table in `accomp.py`, so the injected style names an unbuilt texture (`jazz_swing`)
  to keep testing the refusal.
- `test_staged_harmony.py`, `test_plan_accepts_a_mode`: common practice now checks the key's mode against
  `Style.modes` (major, minor), so `F dorian` is refused there; the test monkeypatches a style that lists dorian
  and asserts it is accepted (the mode parsing it tested is unchanged), and common practice's refusal is asserted
  in `test_style_rules.py`.
- `test_electro_review.py`, `test_unknown_style_in_later_validators_is_a_plain_language_error`: the "known
  styles" list in the message grew by the three new profiles; the test now builds the list from `STYLES`.

Brief deviation: `test_new_styles.py::test_blues_stanza_fails_common_practice` asserts the plan message
("template must be one of ['free'] in the common_practice style") and the applied-chord message for F7, not the
brief's "chords must match": under common practice the per-line violations stop `validate_harmony` before the
group rule runs, so that message is unreachable for this fixture. It is pinned in `test_form.py` instead.

Slice gate: `.venv-music/bin/python -I -m pytest tests/music_spec tests/music_symbolic tests/ace_cover -q` →
**1396 passed, 117 skipped in 53.6 s** (`exp_output/composer_fundamentals_build/scratch/t34_gate.txt`).

Fix round 1 (slice-3 review): a blues `I-held` cadence and `Style.final_also` (the blues song may end with a PC or
a held I7), modal_soul_jazz's dominant seventh with its third outside the mode read as chromatic, modal voice
leading without a leading tone or falling sevenths, and brief wording. No style the snapshots use changed:
`style_regression --diff` prints **no differences**, and no snapshot was rewritten. No old test changed; the new
cases are in `test_new_styles.py` and `test_briefs.py`. Gate: **1409 passed, 117 skipped**.

## Performance slice

Tasks 35 to 40 (commits d000818f..c26a14a1, then the riff-span check in this commit): `feel.py` (a monotone
swing/shuffle timing map that fixes the beat boundaries, plus a laid-back offset), `patterns.py` (the pattern
engine over chord readings and meters; walking bass, boogie bass, riff/ostinato bass and piano, rootless comping on
the Charleston rhythm or anticipating, four drum kits), synthetic snare, hat and ride voices with velocities in
`drums.py`, the optional `riff:` lead-sheet line (sidecar `riff`, `Spec.riff`, `Style.default_riff`), and
`build.py`/`guide.py` rendering the `blues_shuffle`, `jazz_swing` and `soul_jazz_riff` textures with their feel
(`guide --acc texture`). The nocturne and electro_swing textures are not ported (design ruling) and render as
before.

No score changed: the layer is render-only. `style_regression --diff --against 0bc816ab` (the slice start) prints
**no differences** (`exp_output/composer_fundamentals_build/scratch/t41_diff.txt`). No snapshot was rewritten.
Render-side guards: the committed v3 build log `exp_output/final_v3/builds/v3_en_c1/logs/score.json` is reproduced
by `stage_score` once the keys added since are removed (`test_texture_build.py::test_v3_build_log_unchanged`), the
electro drum stem through the new `drums.render` matches a hash captured before the change
(`test_patterns.py::test_electro_drum_render_byte_identical`), and electro builds keep two-field drum items.

`style_regression --table --against 0bc816ab` (`scratch/t41_table.md`):

| draft | pass | failing gates | group means | changed scores |
|---|---|---|---|---|
| v3_en_c1 | yes | none | harmony 0.88; melody 0.96; rhythm 0.77; text 1.00 | none |
| v3_en_c1f | yes | none | harmony 0.88; melody 0.96; rhythm 0.77; text 1.00 | none |
| v3_en_c2 | yes | none | harmony 0.80; melody 0.94; rhythm 0.67; text 1.00 | none |
| v3_en_c2f | yes | none | harmony 0.76; melody 0.92; rhythm 0.67; text 1.00 | none |
| v3_en_c3 | yes | none | harmony 0.93; melody 0.95; rhythm 0.64; text 1.00 | none |
| v3_en_c3f | yes | none | harmony 0.93; melody 0.95; rhythm 0.64; text 1.00 | none |
| v3_ru_c1 | yes | none | harmony 0.86; melody 0.95; rhythm 0.77; text 1.00 | none |
| v3_ru_c1f | yes | none | harmony 0.87; melody 0.96; rhythm 0.77; text 1.00 | none |
| v3_ru_s1 | yes | none | harmony 0.87; melody 0.96; rhythm 0.92; text 1.00 | none |
| v3_ru_s2 | yes | none | harmony 0.76; melody 0.92; rhythm 0.81; text 0.99 | none |
| es_en_a1 | yes | none | harmony 0.86; melody 0.96; rhythm 0.60; text 1.00 | none |
| es_en_a2 | yes | none | harmony 0.94; melody 0.93; rhythm 0.90; text 0.95 | none |
| es_ru_a1 | yes | none | harmony 0.87; melody 0.96; rhythm 0.74; text 1.00 | none |

Test changes (old tests whose expectations or setup moved; no expectation loosened):

- `test_electro_texture.py`, `test_texture_by_style`: `jazz_standard`'s texture `jazz_swing` is built now (in the
  pattern engine), so `texture_for("jazz_standard")` returns it; the refusal is asserted for an unknown style.
- `test_electro_texture.py`, `test_build_refuses_a_style_without_a_texture`: the injected style names an unbuilt
  texture `tango` (`jazz_swing` was the unbuilt example until Task 40) to keep testing the refusal.
- `test_meter_render.py`: a new test pins the 3/4 right hand's support on all three beats (the waltz pattern;
  slice-2 ruling). Nothing it pins changed.

Brief deviation: the v3 comparison (Task 40, F21) also drops `style`, `texture` and `drums` (added by the
electro-swing work; the committed v3 logs predate it) and compares the `musicxml` path by file name (the log names
its own build directory). The swing ratio first kept the plan's line (2.0 at 100 bpm and slower to 1.2 at 240 bpm);
fix round 1 replaced it with the report's curve (see *Performance slice fix round 1*).

Render smoke: `pytest tests/music_symbolic -m render_smoke` (one bar per texture through sfizz and Salamander, CPU)
→ **3 passed in 1.35 s** (`scratch/t41_smoke.txt`).

Slice gate: `.venv-music/bin/python -I -m pytest tests/music_spec tests/music_symbolic tests/ace_cover -q` →
**1466 passed, 117 skipped, 3 deselected in 38.8 s** (`scratch/t41_gate.txt`; the 3 deselected are the smoke
tests).

### Performance slice fix round 1

After the slice-4 review (`.superpowers/sdd/2026-12-21-composer-fundamentals/slice-4-review.md`, Important 1-3 and
the docs/drift minors). Every deviation from the plan and the design that the performance layer now carries:

- **Swing curve (changed).** The jazz-style report wins over the plan (brief): `feel.swing_ratio_for` is piecewise
  linear through 1.0 at 80 bpm, 1.5 at 100 bpm and 1.3 at 200 bpm, clamped outside: straight eighths in a 55-80 bpm
  ballad (report line 403, "no 2:1 eighths"), the vocal band 1.3-1.5 over 100-200 bpm (line 402; one map for every
  part, so the vocal's band sets it), ~1.3 when fast. Pinned in `test_feel.py` at 55, 70, 80, 90, 100, 120, 150,
  200, 240 and 300 bpm; the map stays monotone (tested at five tempos). The shuffle stays 2:1.
- **Vocal laid back 20 ms (new).** The swing feel (`jazz_standard`) delays the vocal 20 ms (report line 404, the low
  end of 20-30 ms; `feel.VOCAL_LAID_BACK_MS`); the band (comp, bass, drums, the instrumental melody) is not delayed
  (`feel.parts_feel`). A constant delay, not downbeats-only as the report describes (offbeats would stay on time):
  logged as a simplification. score.json records `vocal_laid_back_ms`.
- **Textures are 4/4-only.** `patterns.SUPPORTED_METERS` lists 4/4 for each texture, and `styles.check_profile` now
  fails a style whose meters its texture cannot render (`test_new_styles.py`). `blues` drops 12/8 (a shuffle is
  4/4 plus the feel map) and `jazz_standard` and `modal_soul_jazz` take 4/4 alone (they had inherited the common
  practice set). Backlog: *12/8 pattern textures*.
- **Guide tones (new rule).** `comp_rules` reports `guide_tones_missing`: comp hits whose chord's third or seventh
  neither the comp nor the melody sounding over the hit plays; threshold 0, so the build raises.
- **Clash exemption (new).** For the comp (all three textures are jazz, blues or modal soul-jazz) a guide tone a
  major seventh (or that plus an octave) under the melody's tension is not a clash (`patterns.rubs`): the b7 under
  the 13th of a dominant (the ruling's case: C13 keeps its b7), and, past the ruling, the dominant's 3rd under its
  #9 and a minor chord's b3 under its 9th. Without the last one the guide-tone rule fails on the ii-V and Dorian
  fixtures (a minor 3rd under a sung 9th has no clear place in C3-C5), and the m9 voicing is the same idiom.
  Tests: `test_c13_with_the_13_in_the_melody_keeps_its_b7`, `test_a_voicing_missing_its_third_breaks_the_guide_tone_rule`.
- **Melody-sung tensions count as sounded.** `written_tensions_sounded` counts a written tension the melody sings
  over the span as sounded (the comp leaves out a pitch class with no place clear of the melody).
- **Pattern textures skip the Pianist Transformer**, render on a flat tempo and use no pedal (like electro):
  `build.DRY_TEXTURES`, now derived from `patterns.TEXTURES` (as is `guide.PATTERN_TEXTURES`), not hand copies.
- **Riff figures span at most an octave** (`patterns.parse_riff` refuses a wider one).

No score changed: the snapshot guard prints no differences (see the fix report in the slice-4 report).

## Final review fix wave

After the final whole-branch review (`.superpowers/sdd/2026-12-21-composer-fundamentals/final-review.md`, I1–I5, M1 and M2,
plus the deferred triplet-straddle item). **No score changed**: `style_regression --diff` prints no differences
(`exp_output/composer_fundamentals_build/scratch/final_wave_style_diff.txt`), so no snapshot was rewritten. The
nocturne v3 build log and the electro drum-stem hash still match. The changes below touch the render and the
validators only.

- **I1, the intro quote (score.py).** When no sung note starts in the draft's last two bars, `build_song` now quotes
  the last two bars that have notes, instead of raising from `max()` on an empty list. A quoted note held past
  the window is cut at the window's end. If the draft has no sung notes, the intro is the chords alone. When the
  last two bars are sung, the intro is unchanged, down to the `form["intro"]` text. The backlog entry is closed.
- **I2, the outro from style data.** A new field `Style.outro` maps each mode to the two outro chords:
  - blues: `IV7 – I7`;
  - jazz_standard: `IVmaj7 – Imaj7` in major and `ivm7 – im6` in minor;
  - modal_soul_jazz (Dorian): the i7 held.

  Styles that leave the field empty keep today's `IV – I` (or the held tonic of a mode): common_practice,
  electro_swing and the nocturne. A new boogie rule, `boogie_chord_clashes == 0`, gates the build. It counts a
  boogie note that is no chord tone and lies a semitone from one (the figure's 6 against the b7 is excepted), so
  the old outro's b7-under-maj7 bar now fails it.
- **Comp rules: tied and blocked tones.** Building every texture over an added intro and outro brought out two gaps
  in the comp rules:
  - A comp note tied into a hit (the anticipation) now counts toward the hit's guide tones.
  - A guide tone or written tension that has no place in C3–C5 clear of the melody is now counted as blocked
    (`guide_tones_blocked`, `written_tensions_blocked`). It is reported, not gated, and is left out of the shares.
    Example: a blues line singing b3 and 4 over I7, or a m9 whose 9th sits a semitone under the sung b3.

  These are the same melody-first exemptions as before: the comp never clashes with the melody.
- **I3, written triplets under swing and shuffle (feel.py).** In `apply_events`, a beat where any event starts or
  ends at 1/3 or 2/3 of the beat is left straight. So written triplets stay where they are written, and in
  other beats the straight eighths still swing. Keeping the whole beat straight keeps the map monotone, and a
  sixteenth next to a triplet in one beat stays ordered. `apply()` for a single position is unchanged.
- **Triplet straddle (staged.py).** A triplet group that starts on a division must not cross a beat, and
  `tuplet_problems` names it. Groups that start on a beat are judged as before.
- **I4, QC sync with the vocal lag (qc.py).** `qc.sync` pairs vocal and piano onsets on the vocal's written onset,
  using the lag that score.json records as `accompaniment_rules.vocal_laid_back_ms`. It then takes the intended
  lag off the measured difference and reports `vocal_lag_quarters`. With no lag, the old pairing is unchanged.
- **I5, the docs.** The handbook's *Blues* section now says 4/4, shuffled by the feel, and that 12/8 waits for the
  12/8 pattern textures. Plan Task 45's caption example is "slow blues shuffle in 4/4".
- **M1, chord symbols (to_musicxml.py).** `chord_symbol` no longer hands our symbol strings to music21 to parse.
  It always builds the symbol from our parse (root, kind and kindStr, plus bass), and the MusicXML `<kind>` now
  carries our symbol as its `text`. One test changed because of this: `test_a_major_seventh_lost_in_export_is_reported`
  matches `<kind text="maj7">major-seventh</kind>` by regex, and its expectation is unchanged. A new test fails if
  music21 is given a figure string to parse.
- **M2, the hypermeter (patterns.contexts).** `hyper_weight` now counts from the draft's first bar, not from the
  intro bars that `build_song` adds. The strong bars are therefore the vocal's phrase starts, and the
  soul_jazz_riff anticipations fall on the weak bars of those phrases.

Tests: `tests/music_symbolic/test_final_review_fixes.py` (intro quote, outro chords, boogie clash rule, every
texture over the added intro and outro, the QC sync with lag, the strong bars), `test_feel.py` (triplets),
`test_meter_staged.py` (straddle), `test_roundtrip.py` (no string parsing). Gate: **1509 passed, 117 skipped, 3
deselected** (`scratch/final_wave_gate.txt`); render smoke 3 passed.

### Final re-review fixes (N1, N2, N6)

Behaviour changed in rule accounting only: `style_regression --diff` shows no differences.
- **N1 (patterns.comp_rules).** A written tension counts as `written_tensions_blocked` only when the melody's
  semitone neighbour is a chord tone or the chord's own tension. A sung alteration of the same degree (natural 9 over
  a written b9, 13 over b13, 11 over #11) the chord does not contain stays a failure in `written_tensions_sounded`.
- **N2 (build.stage_score).** The result carries a `blocked` dict first, so the console line shows the `*_blocked` counts.
- **N6.** `tests/music_symbolic/test_final_rereview_fixes.py`: the N1 probe, a chord-tone neighbour that still
  blocks, the blocked counts in the build report, a late vocal failing the qc sync (0/30/60/100/200 ms), and the
  jazz minor outro ivm7-im6. Gate: 1518 passed, 117 skipped, 3 deselected.

## Acceptance

Blues acceptance draft (Task 44), `--diff` output before `--write`:

```
drafts data/song_spec/drafts/fundamentals/blues_ru_a1.abc: added
```

Justification: `drafts data/song_spec/drafts/fundamentals/blues_ru_a1.abc: added` is a new tracked draft (the approved Russian blues lyrics composed with the staged composer, style blues); no existing entry changed, so there is no `->` line.

Jazz acceptance draft (Task 47), `--diff` output before `--write`:

```
drafts data/song_spec/drafts/fundamentals/jazz_ru_a1.abc: added
```

Justification: `drafts data/song_spec/drafts/fundamentals/jazz_ru_a1.abc: added` is a new tracked draft (the approved Russian jazz lyrics composed with the staged composer, style jazz_standard, bridge declared in Eb, home key Bb); no existing entry changed, so there is no `->` line.

Modal soul-jazz acceptance draft (Task 50), `--diff` output before `--write`:

```
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc: added
```

Justification: `drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc: added` is a new tracked draft (the approved Russian modal lyrics composed with the staged composer, style modal_soul_jazz, F dorian); no existing entry changed, so there is no `->` line.

Modal soul-jazz acceptance draft, recomposed (Task 50 fix round 1). This replaces the first modal_ru_a1 (Db/Gb in chorus 1, different refrains). `--diff` before `--write` (all lines are the one draft, entries changed with `->`):

```
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check findings: [] -> '<absent>'
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check findings 0: '<absent>' -> 'the song does not end on the home note'
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check percentile_vs_real_songs end_final_beats: 93.6 -> 57.2
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check percentile_vs_real_songs end_on_1: 65.5 -> 15.4
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check percentile_vs_real_songs median_phrase_bars: 48.1 -> 24.8
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check percentile_vs_real_songs repetition: 97.6 -> 99.9
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check percentile_vs_real_songs share_steps: 94.6 -> 7.4
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 0 bars: 2.0 -> 1.88
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 0 final_beats: 2.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 0 final_vs_median: 2.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 1 bars: 2.0 -> 1.88
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 1 final_beats: 2.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 1 final_vs_median: 2.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 2 bars: 2.0 -> 1.88
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 2 final_beats: 2.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 2 final_vs_median: 2.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 3 bars: 2.0 -> 1.88
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 3 final_beats: 3.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 3 final_held_beats: 3.0 -> 2.0
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 3 final_vs_median: 3.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 4 bars: 2.0 -> 1.88
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 4 final_beats: 2.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 4 final_vs_median: 1.6 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 5 bars: 2.0 -> 1.88
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 5 final_beats: 2.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 5 final_vs_median: 1.6 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 6 bars: 2.0 -> 1.88
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 6 final_beats: 2.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 6 final_vs_median: 1.6 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 7 bars: 2.0 -> 1.88
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 7 final_beats: 3.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 7 final_degree: 1 -> 5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 7 final_held_beats: 7.0 -> 5.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check phrases 7 final_vs_median: 4.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check song_features end_final_beats: 3.0 -> 1.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check song_features end_on_1: True -> False
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check song_features median_phrase_bars: 2.0 -> 1.88
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check song_features repetition: 0.562 -> 0.781
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc phrase_check song_features share_steps: 0.917 -> 0.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc score_spec bpm: 100 -> 96
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc score_spec held_out key_drift: 0.575 -> 1.0
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc score_spec means harmony: 0.8605 -> 1.0
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc score_spec means melody: 0.8389 -> 0.8667
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc score_spec means rhythm: 0.9048 -> 0.6792
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc score_spec range 1: 77 -> 75
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc score_spec scores harmony bass_motion: 0.5 -> 1.0
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc score_spec scores harmony chord_tone_fit: 0.942 -> 1.0
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc score_spec scores melody conjunct: 0.7778 -> 0.8333
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc score_spec scores melody development: 0.9167 -> 1.0
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc score_spec scores rhythm duration_entropy: 1.0 -> 0.8233
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc score_spec scores rhythm syncopation: 1.0 -> 0.5
drafts data/song_spec/drafts/fundamentals/modal_ru_a1.abc score_spec seconds: 38.4 -> 40.0
```

Justification: every `->` line belongs to `data/song_spec/drafts/fundamentals/modal_ru_a1.abc`, recomposed under the new hold_mode and refrain rules: it is now a pure F dorian vamp (Fm7 / Bb7, melody C Ab Bb Eb D C, no Db or Gb) and both refrains sing the same notes and rhythm. The bpm 100 -> 96; held_out key_drift 0.575 -> 1.0 and harmony 0.86 -> 1.0 (the mode is held); rhythm mean 0.90 -> 0.68 (syncopation 1.0 -> 0.5, duration entropy lower: the repeated cell is simpler); phrase_check now notes that the song does not end on the home note (the refrain ends on C5, the fifth), and its phrase bars are 1.88 (a rest at the line end); no other entry changed.
