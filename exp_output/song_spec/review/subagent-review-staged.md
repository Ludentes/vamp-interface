# Review of 28d9de6: staged.py and staged_run.py

Scope: `scripts/music_spec/staged.py` (stage validators, Style profile, assemble) and
`scripts/music_spec/staged_run.py` (Kimi runner), checked against
`docs/research/2026-12-20-composing-process-handbook.md`, `compose.py`, `lyrics.py` and the real lyrics.
Read and test only: nothing in `scripts/` or `tests/` was edited and nothing was committed.

Line numbers refer to the committed 28d9de6. While this review ran, someone else left an uncommitted edit to `staged.py`: the same-group rhythm and pitch checks are now keyed on stress pattern and on rhythm. It moves lines after about line 427 down by 2, and it does not fix M4 (the comparisons still use `.split()` on raw text). The probes import the working tree, so they ran against that edit.

Existing tests: `pytest tests/music_spec -k staged` gives 5 passed.

Probes: `exp_output/song_spec/review/repro-staged/p01..p18*.py`, plus the shared fixture `_common.py`. Run them
from that directory with `uv run --no-project python pNN_*.py` (the `-I` flag would hide `_common`). Progress
log: `exp_output/song_spec/review/progress-staged.md`.

## High

**H1. Retry prompts present the rejected answer as a fixed earlier stage.** `staged_run.py:131` stores
`artifacts[stage] = parse_json(answer)` before validating it. `prompt()` at `staged_run.py:80` then lists every
stage in `artifacts` under "EARLIER STAGES (fixed, build on them)". So on attempt 2 the model is told to build on
the harmony it just got wrong, and in the same prompt is told to fix it. If attempt 2 cannot be parsed, attempt
1's artifact stays and is shown again as fixed, while "Previous answer" shows attempt 2's text. After a final
failure, `artifacts.json` holds the rejected artifact with no marker.
Failing input: harmony attempt 1 `"C F | C"` (rejected), then attempt 2 unparsable. Attempts 2 and 3 both list
`"harmony"` containing `C F | C` as fixed. Repro: `p05_runner_failed_artifact_as_fixed.py`.
Fix: validate into a local variable, assign `artifacts[stage]` only on a pass, and exclude the current stage
from `done`.

**H2. The brief numbers lines from 0, but the repair feedback numbers them from 1.**
`facts_table` (`staged_run.py:71`) prints "LYRIC LINES (0-based)", "line 0 …", similar pairs such as `(0, 1)`,
and `climax_line` is 0-based. Every violation in `staged.py` says `line {i + 1}` or `lines {j + 1} and {i + 1}`.
A repair round therefore points at the wrong line under the brief's own numbering.
Failing input: the fixture with line 0's chords set to `C F | C`. The brief calls that line "line 0"; the
violation says "line 1: a HC needs …". Repro: `p18_line_numbering_mismatch.py`.

**H3. The plan accepts bar counts the rhythm stage can never satisfy, and nothing goes back to the plan.**
`validate_plan` (`staged.py:183`) only checks that each line has 1–4 bars. The rhythm rules set a floor on a
line's length: at most 20 % of notes shorter than an eighth, and the last syllable held with breath ≥ 3.
For 13 syllables that floor is 13.5 eighths. On the real RU lyrics, 3/4 × 2 bars, 6/8 × 2, 2/4 × 3 and 4/4 × 1
all pass the plan with no violations, yet 6–8 of the 8 lines are then unsatisfiable. A 3/4 plan is a natural
choice for a Chopin nocturne. The runner (`staged_run.py:121-147`) repairs only the current stage, so the run
burns every rhythm round and stops with `failed_at: rhythm`. Repro: `p10_plan_infeasible_bars.py`.
Fix: in `validate_plan`, require `bars * bar_len ≥ 0.85 * syllables + 2` (or similar), and/or let the runner
report "infeasible because of the plan" back to the plan stage.

## Medium

**M1. "Within a beat of its chord" is a quarter of a bar, which is a beat only in 4/4 and 12/8.**
`staged.py:469` uses `bar / 4`. That gives 1.0 eighth in 2/4 (half a beat), 1.5 in 3/4 (beat = 2) and 1.5 in
6/8 (beat = 3). Failing input: 3/4, chords `C | F | G`, skeleton `E4 | F4 | D4`, rhythm `~4 2 | 2 _2 2 | 6`,
pitches `C4 A4 F4 E4 D4`. The skeleton F4 is sung exactly one beat after its chord and is rejected with
"leaves its skeleton"; every other stage passes. Repro: `p02_weight_and_beat_window.py`, which also prints the
`weight()` grids. Those grids are correct for all five meters.

**M2. A rest at a chord onset excuses that chord's skeleton note entirely.** In `staged.py:467-469`, the
`sounding(ct) is not None` guard skips any chord whose onset falls on a rest. A melody that rests at each chord
change never has to sing its skeleton, apart from the line's last note. Failing input: 3 bars, chords
`C | F | G` / `C | F | G C`, rhythm `~2 2 4 | ~4 4 | 6 ~2`, pitches `G4 G4 F4 D4`. Skeleton notes E4 and F4 are
never sung near their chords, and all five stages pass. Repro: `p09_skeleton_excused_by_rests.py`.

**M3. A melisma slot after a rest gets through.** `staged.py:385` rejects `_` only as the very first token,
and the rest-in-word check (`:398-402`) looks only between two syllables.
- `"~1 _1 2 2 2 | 4 _2 ~2"` passes rhythm and surface. `assemble` writes `~:1 _:D4:1 the:C4:2 …`, and the
  sidecar line becomes `"_ the night is long _"`. The scorer's `spec.syllable_tokens` then glues that melisma
  onto **the previous line's** last syllable: "low" gets 2 notes.
- `"~2 2 2 2 | 3 ~1 _2 ~2"` (a rest inside the syllable "low") passes too.

Repro: `p04_melisma_after_rest.py`. Fix: reject a `_` whose previous slot is a rest.

**M4. Lines of one melody are compared as raw text.** `staged.py:413` compares the rhythm strings and `:504`
the pitch strings, both with `.split()`. The format calls `|` "optional and only for reading", yet
`"~2 2 2 2 | 4 _2 ~2"` vs `"~2 2 2 2 4 _2 ~2"` gives "same rhythm" as a violation. The same happens for `2` vs
`2.0`, for `|` in the pitch string, and for `E#4` vs `F4`. Repro: `p03_same_group_text_compare.py`.
Fix: compare `parse_rhythm(...)` and `[midi(x) ...]`.

**M5. Any key name starting with A–G passes the plan, and is read as a major key.** `key_of` (`staged.py:146`)
calls `pitch_class(k.rstrip("m"))`, and `pitch_class` ignores unknown characters.
- `"A minor"`, `"Ebmin"`, `"C dorian"` and `"Gx"` all pass `validate_plan`, with `minor=False`. Every later
  stage is then validated in the wrong mode.
- `assemble` writes the key into the lead, and `from_abc` raises `AbcError: Unsupported key` downstream.
- `run()` still reports success, because `compose.build` does not parse ABC.

Repro: `p06_key_and_pitch_names.py`, `p07_bad_key_reaches_abc.py`. Fix: `re.fullmatch(r"[A-G][#b]?m?", key)`.

**M6. The leading-tone rule ignores the chord.** `staged.py:487` fires on every pitch class tonic+11. That
includes B as a plain chord tone of V while the line stays on V for a half cadence. Failing input: HC line
`C | G`, pitches `E4 G4 E4 G4 B4 G4` (G–B–G over G). It is rejected with "the leading tone must rise", and all
other stages pass. The handbook frames this rule as V(7) → I. Repro: `p08_leading_tone_any_chord.py`.
Fix: apply the rule only when the next note sounds over a tonic-role chord, or at the chord change.

**M7. `midi()` loses the octave carry for Cb and B#.** `staged.py:139` gives `midi("Cb4") = 71` (should be 59)
and `midi("B#3") = 48` (should be 60). Cb is the 4th degree of Gb major and the 6th of Ebm, both keys in
`FLAT_KEYS`. `Db5 Cb5 Bb4` becomes intervals +10, −13, which triggers false leap, gap-fill and range
violations. Repro: `p06_key_and_pitch_names.py`.

**M8. The Style profile does not reach the LLM brief or the violation messages, many rules are hard-coded,
and the chord vocabulary blocks jazz.** This bears directly on the "jazz or quarter-tones" question.
- **The brief:** the stage sections of the handbook are shared by every style, so a profile with other limits
  still tells the model "≥ 75 %", "80 %", "20 %", "a sixth" and "octave and a third".
- **The messages:** they hard-code "larger than an octave" (`:498`), "larger than a sixth" (`:302`) and
  "octave and a third" (`:508`), whatever `max_leap`, `skeleton_max_leap` and `max_range` say.
- **Rules outside the profile:**
  - interval sizes: skeleton step ≤ 4 semitones; non-chord-tone step ≤ 2; gap-fill return ≤ 4;
  - timing: last syllable held 3 eighths with ≤ 2 of breath; the `bar/4` window; 25 % missing skeleton;
  - plan limits: bpm 50–140; 1–4 bars per line;
  - harmony: the first chord's role must be `"T"`;
  - scale degrees: `degree()` uses fixed major/minor tables, so modal styles get `None`;
  - tendency tones: leading tone = tonic+11; the seventh rule only for quality `"7"`;
  - line pairing: the `similar_lines` thresholds.
- **The chord vocabulary:** `spec.QUALITY_INTERVALS` cannot read `G9`, `G13`, `G7b9`, `Cadd9`, `Dm9`, `C6/9`,
  `CM7`, `Bø7` or `Cmaj`. A jazz profile is therefore not "just a new profile": `parse_chord` and the brief
  must change too.

Repro: `p17_style_profile_not_reaching_prompt.py`, `p14_chord_vocabulary_and_seventh.py`.

**M9. The plan forces the verse and the chorus to share a melody.** `similar_lines` (`staged.py:122`, enforced
at `:197-201`) pairs lines across sections. On the real RU lyrics it pairs verse line 4 and chorus line 6
(1-based; patterns `/x/xx/xx/xx/`). Giving the chorus line its own melody is a hard violation, although verse
and chorus usually contrast. Repro: `p10_plan_infeasible_bars.py`, last line. Suggest: pair only within a
section, or make cross-section pairs advisory.

**M10. A primed variant has no rhythm or pitch constraint at all.** Rhythm and surface sharing apply only to
identical letters (`staged.py:412`, `:503`), so the period's A' can differ from A from the first note. Failing
input: line 2 (A') with rhythm `~3 1 3 1 | 4 _2 ~2` and pitches `G4 A4 G4 D4 C4` passes all five stages.
Exact repeats whose syllable counts differ (allowed up to 3) share nothing below the skeleton either.
Repro: `p16_primed_variant_unconstrained_surface.py`.

## Low

**L1. Chord roles ignore chord quality, and slash chords count as root position.** In C major, `Gm C`, `G/D C/G`
and `Cm F | G C` are all accepted as a PAC or as "starting on I". `staged.py:73-74`, `:255`; repro `p14`.

**L2. The climax checks demand a strictly unique peak.** They use strict `>` in line order
(`staged.py:310`, `:500`). If an earlier line of another melody ties the top note, the climax fails. Failing
input: three lines whose skeletons all peak at F4, with `climax_line` 2. Repro: `p11_climax_tie.py`.

**L3. `facts()` can attach end punctuation to the wrong line.** It rebuilds raw lines with a different filter
from `parse_lyrics` (`staged.py:110`): `startswith` is tested on the unstripped line, and punctuation-only
lines are kept. An indented `# note` or ` [verse]`, or a line holding only `—`, shifts every later
`end_punct`. Repro: `p13_facts_end_punct_misaligned.py`. The real files are not affected.

**L4. `parse_json` is fragile** (`staged_run.py:110`). It fails on ```` ```JSON ````, on a one-line fence, on a
trailing example block (it takes `blocks[-1]`) and on bare JSON inside prose. Each failure costs a repair round.
Repro: `p15_runner_parse_and_exits.py`.

**L5. Exit handling loses information.**
- A quota stop (kimi-delegate exit 75) becomes `SystemExit("…")`, which is process exit 1, so a caller cannot
  tell it from an ordinary failure.
- Exit 65, any other non-zero exit, and `subprocess.TimeoutExpired` escape `run()` before `log.json` or
  `artifacts.json` are written.

`staged_run.py:102-106`, `:169`; repro `p15`.

**L6. Tendency tones at line ends are never checked, and the seventh rule is narrow.** The checks loop over
`slots[:-1]` per line (`staged.py:485`), so a leading tone or a V7 seventh on a line's last note is never
checked. The seventh rule also skips `7sus4`, 9 and 13 chords.

**L7. Smaller items.**
- PC (plagal) allows the skeleton to end only on degree 1. The common "amen" soprano ends 6→5 or 4→3.
- `FLAT_KEYS` lacks `Abm` and `Cb`. Only the spelling is affected: compose writes explicit accidentals.
- In 3/4, two chords per bar change in the middle of beat 2.
- `written_by` hard-codes "Kimi K3.1 Pro", but `KIMI_DELEGATE_MODEL` can override the model. kimi-delegate's
  stderr line names the model it actually used.
- `validate_plan` raises a TypeError on `bpm: null`, which surfaces as "could not read the answer".

**L8. Lyric-data observations** (`p01_facts_real_lyrics.py`):
- The EN lyric lines carry no end punctuation, so the comma/PAC rule never fires for EN, and the brief shows
  "ends 'none'" on every line.
- EN "one" in "share one rhythm" is unstressed, while "+One" in the chorus is stressed.
- RU stresses, proclitic merging (`втём`, `втакт`), function words (`за`, `и`, `не`, `их`, `я`, `как`) and end
  punctuation all look right.

## Checked and fine

- **`assemble()` → `compose.build()` → `from_abc` + `attach_sidecar` round trip.** Pitch, onset, duration and
  token come back exact on the real RU and EN lyrics in 6/8, 3/4 and 4/4, keys Ebm, F#m and Bb, with notes tied
  across barlines, melismas and rests: 18/18 combinations (`p12_assemble_roundtrip.py`). The only lead-sheet
  defect found is the melisma-after-rest case in M3.
- `weight()` grids are correct for all five meters.
- `degree()` excludes the right pitch classes in minor and major.
- The primed-group "only the last bar may differ" logic is correct for harmony and skeleton.
- The cadence degree sets match the chord tones of V, I, vi and VI.

## Files written

- `exp_output/song_spec/review/subagent-review-staged.md` (this report)
- `exp_output/song_spec/review/progress-staged.md`
- `exp_output/song_spec/review/repro-staged/_common.py`, `p01_facts_real_lyrics.py`,
  `p02_weight_and_beat_window.py`, `p03_same_group_text_compare.py`, `p04_melisma_after_rest.py`,
  `p05_runner_failed_artifact_as_fixed.py`, `p06_key_and_pitch_names.py`, `p07_bad_key_reaches_abc.py`,
  `p08_leading_tone_any_chord.py`, `p09_skeleton_excused_by_rests.py`, `p10_plan_infeasible_bars.py`,
  `p11_climax_tie.py`, `p12_assemble_roundtrip.py`, `p13_facts_end_punct_misaligned.py`,
  `p14_chord_vocabulary_and_seventh.py`, `p15_runner_parse_and_exits.py`,
  `p16_primed_variant_unconstrained_surface.py`, `p17_style_profile_not_reaching_prompt.py`,
  `p18_line_numbering_mismatch.py`
- Probes p05, p15 and the fixture wrote scratch files under `/tmp/staged_probe_*` and `/tmp/staged_run_*`
  (temporary, disposable).
