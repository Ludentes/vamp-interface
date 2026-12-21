---
status: live
topic: music-generation
---

# Electro-swing style profile: design

**Classification: architectural.** The decisive fact: beat-weight and style rules move out of `staged.py` into a
module that `spec.py`, `score_spec.py`, `phrase_check.py` and `align.py` also read. That changes an interface the
scorers depend on. The guide renderer also gains a second accompaniment texture.

Research: `docs/research/sources/2026-12-21-jazz-style/report.md`, especially *Rules for our jazz profile*. Backlog
entry: `docs/music-backlog.md`, *Jazz style profile*. Kirill chose the first target: electro-swing in the manner
of Parov Stelar.

## Goal and acceptance

The goal is an electro-swing version of the main Umka song (`umka.v3.{en,ru}.txt`). It is composed by the staged
composer under an `electro_swing` profile, rendered as a guide, and sung by ACE-Step in cover mode.

It is done when:

- the draft passes every `electro_swing` stage validator and the score_spec gates;
- the common-practice drafts in `data/song_spec/drafts/` validate exactly as before, and all existing tests pass;
- the guide renders at 115–130 bpm with the electro-swing accompaniment;
- the ACE covers (noised start K=2, electro-swing caption) pass melody kappa ≥ 0.5 and the recall gates, and keep
  the pushed syllables (see *Timing spike*);
- MP3s are ready for listening, next to a plain-ACE "just generate" baseline with the same caption.

## Approaches

- **Recommended: the composer profile in full, a minimal guide texture, and a timing spike before any swing
  rendering.** Pushes, harmony and form are certainly needed, because the composer must write them and the
  checkers must accept them. Swing micro-timing is uncertain. At 122 bpm a 16th-note swing shift is 12–24 ms and a
  1.5:1 eighth shift is about 48 ms, both below ACE's 200 ms code frame. ACE may also swing by itself when the
  caption asks. So swing rendering waits for a measurement.
- **Everything in the research table**, including `jazz_standard`, walking bass, laying back and swing rendering.
  This builds a lot that the first song does not need, so it is rejected for now.
- **Caption only:** plain ACE with an electro-swing caption, and no composer change. This is the "just generate"
  baseline. It is run as a comparison in the acceptance run, not as the design.

## Boundaries

- **New module `scripts/music_spec/styles.py`** owns style knowledge:
  - the `Cadence` and `Style` dataclasses and the `STYLES` registry, moved out of `staged.py`;
  - the chord-quality helper;
  - `felt_position`, the push rule.

  `staged.py`, `spec.py`, `score_spec.py`, `phrase_check.py` and `align.py` import from it. Today `score_spec`
  "imports nothing from staged"; that stays true, because both import `styles` instead.
- **Deletion test:** delete `styles.py` and every consumer breaks in the same way. So the module is a real seam,
  not a pass-through.
- **The style travels with the draft.** `assemble()` writes a `style:` header into the lead sheet; `compose.py`
  copies it into the `.lyrics.json` sidecar; `attach_sidecar` sets `Spec.style`, which defaults to
  `"common_practice"`. The ABC is unchanged. A draft without the key is common practice, so every existing
  draft keeps working.

## Components

**Style fields (in `styles.py`).** Every new field has a default that reproduces today's common-practice behaviour.

| field | common_practice | electro_swing | used by |
|---|---|---|---|
| `meters` | all of `METERS` | `{"4/4"}` | plan |
| `bpm_range` | (50, 140) | (115, 130) | plan (replaces the constant) |
| `start_on_tonic` | True | True | harmony (replaces the constant) |
| `section_bars_multiple` | 1 | 8 | plan: the bars of each lyric section must be a multiple |
| `push_offsets` | () | (1.0, 0.5) eighths | rhythm, score_spec, phrase_check, align |
| `max_push_share` | 0.0 | 0.3 | rhythm; plan (minimum pushes per line); score_spec gate G6_pushes |
| `extensions` | `{}` (none) | by chord quality: maj +9, 6, #11; dom +9, 13; m7 +9, 11; m6 +9; ø7 +11, b13 (added after review, from the research table); dim7 none | `chord_tones` (replaces `stable_extensions`, same meaning) |
| `role_needs_quality` | False | True: D only for dominant-quality chords, PD ii only as m7/ø7/m | `role` |
| `roles` | as today | as today, plus 1 → D (bII7) and 10 → D (bVII7) | `role` |
| `cadences`, `final`, `closing`, `open_` | as today | PAC = V7–i or V7–I6 at the end; HC = ends on V7; PC, DC as today | harmony, skeleton |
| `leading_tone_rises` | True | False | surface |
| `seventh_falls` | True | True | surface |
| `stress_on_beat` | 0.8 | 0.8 (pushes count as on the beat) | rhythm |
| `blue_notes` | `{}` | intervals above the tonic: major key b3, b5, b7; minor key b5 (by key mode) | surface, score_spec in-key share |
| `min_syllable_s` | 0.15 | 0.11 (a sixteenth at 130 bpm is 0.115 s) | rhythm, score_spec gate G5 (replaces the shared constant) |

Electro-swing chord vocabulary: i, im6, im7, iv, ivm6, V7, V7b9, bVI7, VI7, I6, I6/9, dim7 as a passing chord,
and V7/V. The chord reader already parses these. It goes in the brief, not in a check.

**The push rule.** `felt_position(onset, next_onset, meter, style)`: take a stressed syllable at position p, in
eighths from the bar start. For each offset d in `push_offsets`: if p + d has weight ≥ 0.5 and no next syllable
starts before p + d (the syllable is held, or a rest runs through p + d), then the syllable's felt position is
p + d. Otherwise it is p.

The function is pure, works on positions, and gives a common-practice style back its input unchanged. Consumers:

- `validate_rhythm`:
  - the stress-on-beat test uses the felt position;
  - the downbeat test is met when a pushed stressed syllable is held over the downbeat;
  - a new check: pushed stressed syllables / all stressed syllables ≤ `max_push_share`;
  - the message names the pushed syllables.
- `rhythm_feasible`: the search lets a stressed syllable sit at p when p + d is a beat and the syllable is held
  over it. Without this, the pre-check would declare push-only rhythms impossible.
- `score_spec.text_scores`: stress fit and the downbeat score use the felt weight.
- `score_spec.rhythm_scores`: a pushed stressed syllable is not counted as syncopation.
- `phrase_check` and `align`: they use the felt weight wherever they use `metric_weight` for a sung syllable.

`metric_weight` and `weight()` themselves stay unchanged: the research found that the melody's metric hierarchy
is the same in jazz.

**Blue notes.** Swing-era melody bends the 3rd, 5th and 7th of the key flat. A style's `blue_notes` are
treated in two places:
- in `validate_surface`, a blue note sounding over a tonic or dominant-role chord counts as a stable tone, like an
  extension (it may sit on a beat and be held); over other chords it is a non-chord tone and follows today's
  step rules;
- in `score_spec`, the in-key share counts blue notes as in key.

Common practice has none, so nothing changes there. The brief tells the composer that blue notes are colour,
used on a few held notes, mostly the b3 over a major tonic or the b5 as a passing note.

**Syllable floor.** `MIN_SYLLABLE_S` (0.15 s) becomes the style field `min_syllable_s`. It is read by
`validate_rhythm` and by score_spec gate G5, which today share the constant. Electro-swing sets 0.11 s, so swing
patter on sixteenths fits at 115–130 bpm; common practice keeps 0.15. `MAX_BREATHLESS_S` stays shared.

**Plan check for sections.** With `section_bars_multiple` = 8, the bars of each lyric section must sum to a
multiple of 8. A v3 verse of 4 lines × 2 bars passes. Instrumental intro bars are outside the lyric plan, and the
guide builder already adds them.

**Brief.** `staged_run.py --style electro_swing` already passes the profile name. Each stage's brief gets the
profile's limits and a new handbook section, *Electro-swing*, written into
`docs/research/2026-12-20-composing-process-handbook.md`. It has three parts:
- the chord vocabulary;
- pushes: where they go (just before beats 1 and 3), and that at most 30 % of stressed syllables may be pushed;
- short repeating hook lines.

**Guide accompaniment (`scripts/music_symbolic/accomp.py`).** A second texture, `electro_swing`, is selected by
the draft's style (the build reads it from the sidecar):
- kick on every beat;
- clap on 2 and 4;
- bass: the chord root on 1, the fifth on 3, and the root an octave up on the "and" of 4;
- piano chord stabs on the "and" of 2 and the "and" of 4, voiced by the existing `voicing()` with its clash rules.

The drums are synthesized in numpy (a sine-sweep kick and a noise-burst clap) into their own stem and mixed in
`stages_audio.py`. No new sample dependency is added; there is no drum kit installed, and a guide does not need
a good one. The current texture stays the default.

**Caption.** An `electro_swing` caption template goes in the ACE driver: "electro swing, swing house, brass
section, horn stabs, upright piano, vinyl crackle, four on the floor, sidechain, 1920s jazz vocal, {bpm} bpm". It
names a genre, not an artist.

## Timing spike

The question: does ACE's electro-swing take swing, and keep our pushed syllables, when the guide is straight?

The spike runs after the first guide renders. It compares three things on the same draft:
1. plain ACE with the caption;
2. a cover of the straight guide;
3. a cover of a guide with offbeat eighths delayed to a 1.5 ratio. This is a throwaway MIDI retime before the
   OpenUtau render.

It measures, on the separated vocal and on the drums:
- **onset swing ratio:** the offbeat-eighth inter-onset ratio;
- **push survival:** the share of pushed syllables whose onset lands within 60 ms of the guide's onset.

What the result decides:
- If the straight-guide cover already swings, or the swung guide adds nothing measurable, swing rendering is
  not built.
- If the swung guide helps, a `swing` field (ratio per part) is added and applied at MIDI-render time. Spec
  durations stay straight.

## Data flow

1. lyrics
2. `staged_run.py --style electro_swing` (the brief and the validators read the profile)
3. lead sheet with `style:`
4. `compose.py`: ABC plus a sidecar with `style`
5. `Spec.style`: the scorers apply the push rule
6. `scripts/music_symbolic` build: the electro_swing texture and drum stem
7. guide
8. the ACE cover driver: noised start K=2, electro_swing caption
9. the harness (unchanged)

## Errors

- An unknown style name: the existing validator message (`unknown style ...; known: ...`), and the same text
  from `attach_sidecar`.
- A bpm, meter or section length outside the profile: a plan violation in plain language, naming the allowed
  range.
- Too many pushes: a rhythm violation naming the pushed syllables and the share.
- The texture chosen for a style that has none: the build fails with the style name. There is no silent fallback.

## Testing

- **Regression first.** A test runs every stage validator on all committed drafts (`data/song_spec/drafts/**`)
  and on the `umka_v3`/`v3b` staged artifacts, and compares the violation lists with snapshots taken before the
  refactor. It must be identical. The score_spec numbers on those drafts must also be identical.
- **Push rule:**
  - `felt_position` cases: a push by an eighth and by a sixteenth onto beat 1 and beat 3;
  - not a push when the next syllable lands on the beat, or when the position after the offset is a weak eighth;
  - common practice returns its input unchanged.
- **Validator cases:**
  - an electro-swing line with two pushes passes;
  - a line over the 0.3 cap fails with the named syllables;
  - the same line under common practice fails stress-on-beat, as today;
  - `rhythm_feasible` accepts a push-only pattern for electro-swing and rejects it for common practice.
- **Blue notes:** a held b3 over a major tonic passes for electro-swing and fails for common practice; a blue
  note over a predominant chord must move by step; the in-key share counts blue notes only under electro-swing.
- **Syllable floor:** a 0.12 s sixteenth-note syllable passes the rhythm check and G5 under electro-swing and
  fails under common practice.
- **Harmony:** bII7 counts as D for electro-swing and as "other" for common practice; a ii that is not m7, ø7 or m
  is not PD when `role_needs_quality` is on; I6 and I6/9 are accepted as the final tonic.
- **Accompaniment:**
  - the kick is on every beat and the clap on 2 and 4;
  - stabs fall only on the "and" of 2 and 4;
  - no stab note clashes with the melody;
  - bass notes stay in the bass range;
  - the drum stem has the expected onset count.
- **Plumbing:** the style survives lead sheet → sidecar → `Spec.style`, and a sidecar without the key gives
  common practice.

## Stage 2: jazz_standard

Added at Kirill's request (2026-12-21): built after the electro-swing acceptance run, on the same `styles.py`,
push rule, chord-quality tables, blue notes and per-style limits. Rules and numbers: the research report,
*`jazz_standard` (second)*. Test song: the main Umka lyrics as a medium swing (about 120–160 bpm).

- **Profile:** 4/4; bpm 100–200; `start_on_tonic` False (may open on ii); cadences PAC = ii–V–I, bII7–I or the
  backdoor iv7–bVII7–I; HC = ends on V7 or a ii–V; a I–vi–ii–V turnaround at a section end counts as open; a
  m7→7 pair a fifth apart is a local PD–D anywhere and need not resolve; 8-bar sections in AABA or ABAC.
- **Accompaniment texture `jazz_standard`:** walking bass in quarters (root or bass note on 1, chord or scale
  tones on 2–3, chromatic or scale approach on 4); rootless voicings 3-7-9-13 / 3-7-9-5 / 3-6-9 by voice
  leading; comping drawn per chord from Charleston ~50 %, half notes ~25 %, quarters ~25 %; ride and hi-hat
  on 2 and 4 in the drum stem; a two-feel bass (half notes) option for ballads.
- **Swing and laying back:** only if the electro-swing timing spike shows that guide timing reaches ACE; then
  per-part ratios (vocal 1.3–1.5, comp 1.6–2.0, ride 2.0–2.5) and vocal downbeats 20–30 ms late, at MIDI-render
  time. Otherwise swing comes from the caption.
- **Acceptance:** the jazz_standard draft passes its validators; electro-swing and common-practice snapshots
  unchanged; ACE covers pass kappa ≥ 0.5 and the recall gates; MP3s next to a plain-ACE baseline.

## Non-goals

These stay in `docs/music-backlog.md`:
- the dance-form arrangement (breakdowns, drops, which come from ACE and the caption);
- quarter-tones;
- new lyrics.

Swing rendering is a non-goal unless the timing spike says otherwise.

## Implementation notes

- Build in a separate git worktree. The English cover run uses `scripts/music_symbolic` while it runs.
- The composer's LLM drafting uses Kimi, the flat-fee office key, as the staged composer does today.
- Code review by an Agent-tool subagent before the acceptance run.

## Open items

- The push numbers come from a rock corpus; there is no sung-jazz figure. The 0.3 cap is a ceiling with margin
  over the rock corpus's 0.228.
- The electro-swing harmony comes from its swing-era sources and tutorials; no corpus count exists.
- Whether ACE carries swing from a straight guide is the timing spike's question.

## Builder check: rulings

The independent builder check (`2026-12-21-electro-swing-profile-builder-check.md`) raised three questions that
change what gets built. Each is settled here; these rulings override anything above that conflicts with them.

- **Ruling: the electro-swing texture reaches ACE through a new guide mode.** Why: the guide's accompaniment
  changed cover results in the Russian spike, and a nocturne bed under a swing melody would pull ACE the wrong
  way. Cover guides are made by `exp_output/final_v3/scripts/render_guides.py` (`--acc steady|build|none`); it
  moves to `scripts/music_symbolic/guide.py` (production code now; the old path keeps a thin wrapper) and gains
  `--acc electro`: dry vocal + kick, clap, bass and stabs from the build, drums mixed 6 dB under the vocal. The
  copy check (`exp_output/ace_ru_cover/probes/guide_leak.py`) runs on the electro covers, and the timing spike
  measures drum onsets in the take. Cost if wrong: one extra guide mode that a caption-only drum layer would
  have made unnecessary.
- **Ruling: the push cap is per song; lines are free.** Why: the 0.3 figure is a corpus share over whole songs,
  and v3 lines have only 3–4 stressed syllables, so a per-line 0.3 would forbid pushes in bridge lines. Per line,
  `stress_on_beat` (0.8, pushes counted as on the beat) still applies and `rhythm_feasible` searches with
  pushes allowed; after all lines pass, `validate_rhythm` adds one song-level check: pushed stressed syllables
  over all stressed syllables ≤ `max_push_share`, naming the lines with pushes. The test becomes: a song with
  pushes in several lines under 0.3 passes; the same song with more pushes fails. Cost if wrong: songs may
  cluster pushes in a few lines, which a listener could find uneven.
- **Ruling: a pushed note is judged against the chord at its felt position (the next chord).** Why: an
  anticipation is heard as belonging to the next beat and is often a tone of the next chord; judging it against
  the old chord would teach the composer to avoid the idiom. `validate_surface` (chord-tone, step and
  tendency-tone rules) and `score_spec.harmony_scores` use `chord_at(felt position)` for pushed stressed
  syllables. The accompaniment does not anticipate changes (stabs and bass stay on the written chord times);
  the "no stab clashes with the melody" test measures each stab against the melody notes sounding at the stab's
  onset, with the pushed note's sounding pitch. Cost if wrong: a brief clash between a pushed melody note and the
  old chord's stab, which is idiomatic in swing.

Settled by the builder as minor calls, recorded here: stabs go straight to MIDI without pedal and without the
Pianist Transformer stage (flat tempo); the caption goes into `exp_output/ace_ru_cover/scripts/run_cover.py`,
the driver with `--noise-start`; pushes onto beats 2 and 4 count, as the push rule says.
