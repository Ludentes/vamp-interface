# Review: branch electro-swing-profile (3734e78..bfada0d)

Correctness review, read-only. The suite passes: `pytest tests/music_spec tests/music_symbolic tests/ace_cover`
gives 469 passed and 1 skipped. Every probe below lives in `exp_output/electro_swing/review/probes/` and runs with
the same command. Probes marked "fails now" reproduce a finding. Probes marked "passes" add coverage the branch
lacked.

## Verdict

Nothing changes for common practice. The changed code paths collapse to the old code when a style has no
`push_offsets`, `blue_notes` or `extensions`. The regression snapshot is real:

- It was written in 4aed027, before the refactor, and never rewritten.
- It covers 35 artifact sets, 82 drafts and 2,988 feasibility cases.
- Most validator runs reach the pass path: surface 24 empty, rhythm 22 empty. Only 2 draft entries have no lyrics.
  9 drafts fail G1 and still produce scores.

I found no High findings. The two Medium findings are both in how the push rule interacts with the rest of the
system.

## Findings

### Medium: a pushed syllable is judged against a chord its pitch never sounds under (melisma)

- `scripts/music_spec/staged.py:657-672` (fpos / chord_for in validate_surface)
- `scripts/music_spec/score_spec.py:291-300` (harmony_scores)

The push rule takes the *syllable's* next onset. Melisma notes are ignored, which is right for rhythm. But
validate_surface and harmony_scores then judge the syllable's *first note* against the chord at the felt beat.

Scenario: 'light' starts at eighth 3 as a sixteenth E4. A melisma A4 starts at 3.5 and runs over beat 3, where the
chord changes C → F. The next syllable comes at 6. felt_position says 'light' is pushed onto 4, so E4 is judged
against F and gets "a note outside the chord must be reached or left by step". In fact E4 sounds only under C,
where it is a chord tone. Common practice accepts the same line. chord_tone_fit drops in the same way: 0.846 under
common practice, 0.815 with pushes.

The ruling ("a pushed note is judged against the chord at its felt position") is meant for a note *held over* the
beat. Fix: for the pitch judgement, treat a note as pushed only when that note itself, plus any rest after it,
reaches the felt beat. Alternatively, apply the felt chord only when no melisma note starts before the felt beat.

Probe: `test_push_melisma.py`. Two tests fail now; the common-practice control passes.

### Medium: the plan stage accepts plans that the song-level push cap makes impossible

- `scripts/music_spec/staged.py:180-182` (validate_plan → rhythm_feasible with push_offsets)
- `scripts/music_spec/staged.py:586-594` (the cap)

rhythm_feasible works per line and treats pushes as free. The 30 % cap is checked only later, in validate_rhythm.

Scenario: an 8-line electro_swing verse of `and a l+ong d+ay` (xx//), one bar per line, groups A A' … A''. No
straight 1-bar rhythm exists, because "and a" before the first beat forces a short note and max_short 0.2 allows
none. With pushes, each line becomes feasible, so validate_plan returns []. But every line then needs at least one
push: 8 of 16 stressed syllables is 50 %, over the 30 % cap. Every rhythm the composer writes fails the cap, and
the stall points at the rhythm stage instead of the plan.

Fix: in validate_plan, also count the lines that are feasible only with pushes, with a lower bound of one push
each. Flag the plan when that bound over all stressed syllables exceeds max_push_share. A cheap way: run
rhythm_feasible without offsets too.

Probe: `test_plan_ignores_push_cap.py`, which fails now.

### Low: phrase_check weighs a pushed note at the felt beat but reads its harmonic function at the onset

- `scripts/music_spec/phrase_check.py:123-126`

Scenario: a line ends with 'low' at eighth 7 over G7. A rest runs over the barline, where C arrives. The final
PNote gets weight 1.0 (felt downbeat) but func 'D' (chord at the onset). So the phrase "ends on the downbeat over
V", which skews end_over_I and share_final_T_or_D for pushed line endings. That is the most common electro-swing
anticipation.

Fix: read `chord_at` at the felt onset as well.

Probe: `test_low_findings.py::test_phrase_check_final_function_ignores_the_push`, which fails now.

### Low: an unknown style crashes every validator except validate_plan with KeyError

- `scripts/music_spec/styles.py:186` (`style_of`)
- callers: `staged.py` validate_harmony, validate_skeleton, validate_rhythm, validate_surface

The design asks for a plain-language unknown-style message. validate_plan gives one. The other validators raise
`KeyError: 'electro-swing'`, for example on a hand-edited artifacts.json or a `--reuse` file with a typo.

Fix: make `style_of` use `get_style`, which raises ValueError with the known names, or return the message.

Probe: `test_low_findings.py::test_unknown_style_in_later_validators_raises_keyerror`, which fails now.

### Low: the align.py CLI cannot apply the push rule and drops a draft's style

- `scripts/music_spec/align.py:94-104`

`main` builds the Spec with `from_abc`, so the style is always common practice, and it has no `--style` option. It
also rewrites `<draft>.lyrics.json` without the `style` key that compose.py put there. The design says align uses
the felt weight, but through its only entry point it never does. Re-aligning an electro_swing draft silently turns
it back into common practice for every scorer and for the build texture.

Fix: carry over an existing sidecar's `style` and accept `--style`.

Probe: `test_low_findings.py::test_align_cli_drops_the_drafts_style`, which fails now.

### Low (known, in the build report): the electro brief still describes a Chopin nocturne

- `scripts/music_spec/staged_run.py:40, 318`

With `--style electro_swing` and no `--song`, every stage prompt says "in the style of a Chopin nocturne for
intimate female voice and solo piano" next to the Electro-swing section. The build report documents this. It is
still a footgun, because the first real electro run is planned through this CLI. Fix: make the default follow the
style, or require `--song` for a non-default style.

Probe: `test_low_findings.py::test_electro_brief_does_not_describe_a_nocturne`, which fails now.

### Low / design gap: score_spec scores electro harmony with common-practice yardsticks

- `scripts/music_spec/score_spec.py:288-340`

The design does not require these, but they will bias any electro-vs-common-practice comparison:

- **Push cap:** score_spec never enforces max_push_share. A hand-made or YuE draft with 80 % pushes gets full
  stress_fit.
- **chord_tone_fit:** counts only `c.pcs`. The style's extensions by quality (9, 13, 11) and blue notes count as
  misses, although the stage validator treats them as stable.
- **cadence score:** counts approach only from V or IV, so bII7 → I and bVII7 → I endings score lower.

No probe.

### Info: assemble now writes `style: common_practice` into every common-practice lead sheet

- `scripts/music_spec/staged.py:731`

As a result compose.py writes `"style": "common_practice"` into the sidecar. This is intended and harmless (Spec
reads the same profile). Still, it is a common-practice output change that the snapshot does not cover, because
the snapshot does not run assemble or compose. Anything that diffs or hashes sidecars will see it.

### Info: the song-final pushed syllable is weighed differently by staged and Spec

- `styles.weight` takes `pos % bar`, so a push past the last bar lands on a "downbeat" (1.0).
- `Spec.metric_weight` maps a time past the last bar into the last bar at pos == length, which gives 0.5.

Both count it as pushed, and only the weight differs. Cosmetic. No probe.

## Checked and found correct

- **felt / felt_position:**
  - Units are right: eighths in staged, quarters in Spec and align (offsets / 2).
  - Strict `>` for the next onset matches the design: a next syllable on the beat cancels the push.
  - Positions after the offset that are weak eighths do not push.
  - Bar boundaries work through `pos % bar` and `bar_at`.
  - The last syllable of a line looks at the next line's first syllable (`total + nxt_first`).
  - A rest through the beat counts, as the design says.
- **rhythm_feasible:**
  - `d + rest <= push` is exactly "next syllable not after the beat".
  - The last syllable's push beyond the line counts as off-beat.
  - `min(ups)` equals felt's first-offset choice for (1.0, 0.5), because only one candidate can be a beat.
  - With pushes off, the search is byte-identical to before: the feasibility snapshot holds.
- **The song cap:** only when there are no other violations, per song, and it names lines and syllables. This
  matches the ruling.
- **validate_surface next chord:** across the line end it uses the next line's first chord. Blue notes count over
  T/D chords only, and elsewhere follow the step rule. Extensions are by quality, and `role_needs_quality` treats
  bII7 and bVII7 as D, and ii as PD only for m7, ø7 or m. The PAC/IAC `last_qualities` accept I6, I6/9 and Imaj7
  and reject I7 and m(maj7).
  - Nit: `_ES_TONIC` does not depend on the key's mode, so Cm7 is accepted as the PAC tonic in C major.
  - Nit: the research table's ø7 extensions (+11, b13) are not in the profile. The design table omits them too.
- **Syllable floor:** staged validate_rhythm and score_spec G5 both read the spec's style. score_spec no longer
  keeps a separate constant for G5.
- **Plumbing:**
  - lead sheet `style:` → compose (validated with get_style) → sidecar → attach_sidecar (sets the style before
    the G1 check, and an unknown style raises ValueError) → `Spec.style`.
  - `_shift_spec` keeps the style through transposition, the only other place that builds a Spec.
  - An absent style means common practice.
- **Composer brief:** byte-identical for common practice. I ran the branch's probe against 3734e78 and it reports
  identical.
- **Build:**
  - The texture is picked by style, and an unknown style fails.
  - The electro build skips Pianist Transformer, overrides the tempo to flat (and logs the flag), and strips the
    pedal. My probe `test_tempo_stage_electro.py` passes; the branch had no test for stage_tempo.
  - The drum stem is mixed dry at 6 LU under the vocal and gets its own stem file.
- **guide.py and the old render_guides.py:** the old 3734e78 script and the new wrapper give byte-identical guide
  audio, score MIDI and metadata (paths aside) for `--acc steady`, `build` and `none` on the en_s5_awata build.
  Probe: `test_guide_wrapper_identical.py`, which passes. It needs the main checkout's git-ignored stems and skips
  without them.

## Tests

Most tests check real behaviour: positions, violations by text, score deltas, MIDI contents.

**Tautological:**
- `test_no_stab_clashes_with_the_melody` and the `stab_clashes` rule. `electro_swing()` removes clashing tones
  with the same `clashes` call over the same `melody_at` window, so they cannot fail unless that filter is deleted.
  That is acceptable as a guard, but it is not an independent check.
- `test_guide_wrapper_still_exposes_the_old_names` checks names only. The old/new output identity is now in my
  probe.

**Missing:**
- push plus melisma: the first Medium finding;
- the plan vs song-cap interplay: the second Medium finding;
- a pushed last syllable of the last line;
- stage_tempo for electro (now in my probe);
- stage_mix with the drum stem (only the branch's probe `drum_stem_level.py`);
- unknown style in the later validators;
- align through its CLI.
