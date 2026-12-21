# Builder check: composer fundamentals design

Spec read: `docs/superpowers/specs/2026-12-21-composer-fundamentals-design.md`. Checked against `scripts/music_spec/styles.py`,
`spec.py`, `staged.py` (validate_harmony), the d2/d3 probe results, the electro-swing staged artifacts and
`docs/music-backlog.md`. Two questions remain, ranked by importance.

## 1. When a style's menu lists a chord, does the menu decide its reading, or do the general rules?

**Question.** For a chord that the style's `chord_menu` lists, does the menu set its `kind`/`function` and switch off
the applied-target rule ("unconfirmed applied" violation)? Or do the general rules (applied candidate → read in the
next chord's key → otherwise `chromatic` with a violation) run first, so the menu only names what is allowed?

**Why it changes the plan.** The general rules, as written, misread the target styles' own chords:
- **Blues in C:** C7 before F7 (bar 4, or bar 1 in quick-IV) reads as V7/IV, so it is applied with function D. Then
  `start_on_tonic` fails on line 1, and the I7 is not a tonic. C7 → G7 (bars 8–9) and F7 → C7 are dominant-quality
  candidates that do not read as V in the next key. Neither chord is diatonic to C major, so both become `chromatic`
  and get the "should go to …" violation. Yet the profile says "I7 IV7 V7 as stable", and *Cadences* says "I7 counts
  as a tonic arrival in a style whose menu lists I7".
- **Modal soul-jazz in F Dorian:** the backlog's target shape is a held i7, then a dominant chord a major third down,
  then a minor seventh a half step up, then back to i7 (Fm7 – Db7 – Dm7 – Fm7). Db7 and Dm7 are outside F Dorian's
  collection, so the "modal kinds" rule does not cover them. Db7 is a dominant-quality candidate whose next-key
  reading is not V, so it becomes `chromatic` and is flagged. The *mediant* rule says "root a third away with a quality
  change" but not whether it is measured from the tonic or from the previous chord. Fm7 → Dm7 has no quality change.
  The design's own acceptance song therefore fails, or passes only through a mechanism the design never states.

The answer decides the order of rules inside `harmony.analyse`. It also decides whether the reading depends on the
style (today `analyse` takes `style`, but the cache key is only (symbol, key, next symbol)). And it decides whether
one chord can carry two readings, such as I7 as tonic for cadences and `start_on_tonic` but V7/IV for tendencies and
chord scales. If I guess wrong, either the blues and modal acceptance songs cannot pass the harmony stage, or the
menu lets any listed chord skip the applied-target check, including in jazz_standard, where that check is the point.

## 2. What lyrics, in what language, do the three acceptance songs use?

**Question.** The plan needs to know:
- Does the modal soul-jazz Umka song reuse the existing Umka v3 lyrics, and in which language: EN, RU or both? Or does
  "our own melody, riff, chords and lyrics" mean new lyrics?
- Who writes the blues and jazz_standard lyrics, and in which language?
- Does the owner approve the lyrics before the staged run?

**Why it changes the plan.**
- **Templates need lyrics of a set shape.** `twelve_bar_aab` needs a repeated first line, so lines 1 and 2 share both
  text and melody. `vamp_16_aabb` needs 16 bars in A A B B. `aaba_32` needs four 8-bar sections. The existing v3
  lyrics are verse/chorus lines, and they will not fit AABB or AAB without being rewritten. So the plan needs a
  lyric-writing task (with a review step) for each song, or an adaptation task for Umka.
- **Language sets the GPU work.** RU and EN covers use different guide settings (G4 guides, RU guide-singer arms, the
  metallic ringing on EN E4 guides). Doing both languages doubles the ACE runs and the listening packs.
- **The repo split may depend on it.** The no-Umka-in-songfirst rule may affect where these artifacts can live.

## Noticed while checking, decidable by the builder (not questions)

- The mechanism *Meter* states for `Metre.weight` is "music21's distinct strength levels map in order onto our five
  values". That does not reproduce the old weights. music21's `beatStrength` has only four levels in 2/4, 3/4 and 6/8,
  so mapping them in order would put 0.75 on 3/4 beat 2, where `Spec.metric_weight` has 0.5.
- The group rule ("the first group start after the downbeat is 0.75") contradicts the old weights in 2/4, 6/8 and
  12/8. In 12/8 the old 0.75 sits on the second group start.
- The stated guard (exact equality on the five old meters) settles this: build the table by rule, apply the group rule
  only to the new additive meters, and test rank-equivalence. The plan should still say so explicitly.
- Probe `d2` also prints a misaligned `m21_accent` column for 4/4 and 12/8 (offset 0.25 → 1.0). Its own docstring says
  the design does not use that column. The `beatStrength` table is correct.
