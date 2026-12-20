# Review of fb77fdd: rhythm variety and skeleton singability

Scope: `scripts/music_spec/staged.py` (`chord_points`, `skeleton_unsingable`, the new block in
`validate_rhythm`, checked against `validate_surface`), the `limits()` text in `scripts/music_spec/staged_run.py`,
and the new and changed tests in `tests/music_spec/test_scorer.py`. Context read: the handbook
`docs/research/2026-12-20-composing-process-handbook.md` (Stage 4, Stage 5) and the saved runs under
`exp_output/song_spec/staged/`. Read and test only: nothing in `scripts/` or `tests/` was edited, nothing was
committed.

Existing tests: `pytest tests/music_spec -q` gives 59 passed.

Probes: `exp_output/song_spec/review/repro-rhythm/p1..p8*.py`, each self-contained. Run from the repo root with
`uv run --no-project --with pronouncing python -I exp_output/song_spec/review/repro-rhythm/<probe>`.
Progress log: `exp_output/song_spec/review/progress-rhythm.md`.

## Summary

The main question has a clean answer: `skeleton_unsingable` matches `validate_surface`'s two skeleton rules
exactly. A brute force over 3000 random lines found no mismatch, so the check never stalls a rhythm the surface
could use, and never passes one where those two rules must fail. The lines covered 2/4, 3/4, 4/4, 6/8 and 12/8,
1 to 3 chords a bar including uneven splits such as 3 in 4/4, rests, and melisma slots; 457 of them were
unsingable.

The problems sit around the check, not in it:

- A rest over the last chord still gets through whenever the quarter-of-chords miss budget is not spent (M1).
- The equal-run limit makes a plan the plan stage accepts impossible to rhythm (M2).
- A rhythm with no slack can satisfy the skeleton rules while the other surface rules still fail every pitch choice (L1).

## High

None found.

## Medium

**M1. A rest over the last chord passes the rhythm stage and every later stage.** The commit message and the
handbook (Stage 4, "Leave room for the skeleton") say "a rest over the last chord makes the line unsingable".
That is not what either function checks. `validate_surface` lets up to 25 % of chord points go missing, and the
last chord is one of them. Its only end rule is that the *last sung note* has the last skeleton pitch, not that
this note sounds at or near the last chord. `skeleton_unsingable` copies the rules faithfully, so it inherits
the gap. en_S1 line 6 was caught only because its other chords had already spent the one miss allowed.

Failing input: the test fixture's second line (`C F | G C`, skeleton `E4 F4 | D4 C4`, PAC), rhythm
`~2 2 2 2 | 3 ~5`, surface `E4 F4 D4 C4`. The closing C4 is sung over G at eighth 8, and the final C chord at
eighth 12 sounds under a rest. All five stage validators return `[]`. Repro: `p3_rest_over_last_chord_passes.py`.

Fix: in both `validate_surface` and `skeleton_unsingable`, take the last chord point out of the miss budget, so
it must be carried by a note sounding at that chord or within a beat of it. In the search, `search(k, ...)` for
`k == len(points) - 1` must not take the miss branch. Alternatively, require that the last sung note sounds at
the last chord onset or starts within a beat of it. Either way, the handbook sentence then becomes true. This
is a rule decision about the cadence note, so the two functions must change together, or the false-stall
equivalence (p1) breaks.

**M2. The equal-run limit makes plan-accepted lines impossible to rhythm.** `validate_plan` rejects a bar count
only below `min_eighths(n)`, which was sized for the short-note share and the held line end, not for the new
run limit. Near that floor almost every note must be an eighth, and the run limit then cannot be met.

Failing input: EN lyrics line 6 (`one but ton and the rooms wake up for me`, `//xxx///xx`, 10 syllables) in 3/4
over 2 bars, which is 12 eighths against a floor of 11.1. Without the run limit a rhythm exists, for example
`1 _1 1 1 1 1 1 1 0.25 0.25 1 ~2.5`. With `max_equal_run = 4`, an exhaustive search finds no rhythm. It searched
in 32nd steps with up to 4 melismas, and it allowed rests anywhere, which is looser than the real rule against a
rest inside a word.

That plan therefore burns every rhythm round and then a restart. Across all real lines (EN and RU) and every
meter and bar count the plan accepts, this is the only combination the new rule newly blocks (p4). Eleven other
combinations were already infeasible before this commit, in line with the earlier review's H3. Repros:
`p4_equal_run_feasibility.py` (a sweep in half-eighth steps) and `p5_equal_run_32nds.py` (the proof at full
resolution, about 55 s).

Fix: add a rhythm-feasibility check to `validate_plan`. A small DP like the one in p4 runs in under a second for
all lines. Alternatively, raise `min_eighths` by about one eighth for lines that are mostly unstressed runs. The
DP is the robust choice, since the floor formula keeps drifting from the rule set.

## Low

**L1. "Singable" is necessary, not sufficient: with no slack, the other surface rules can still make every
surface fail.** The check models only the skeleton-presence rules. With fewer than 4 chords, no misses are
allowed. If the rhythm also gives exactly one note per chord, the surface pitches are forced to the skeleton,
and the tendency-tone, gap-fill and leap rules can then rule out every surface.

Failing input: 2/4, `C | G | C` (IAC), skeleton `C5 | B4 | G4` (passes `validate_skeleton`), rhythm
`4 | 4 | 4`. `skeleton_unsingable` returns `None`, yet 0 of 27,000 surfaces (every pitch from 55 to 84 on each
note) pass `validate_surface`, because the leading tone B4 must rise or step down and here it falls a third to
G4. Repro: `p7_singable_but_no_surface.py`.

This is the same stall class as en_S1, through a different rule. Possible responses:

- List it under the handbook's "Known gaps in the checks".
- Have the skeleton stage apply the tendency-tone rule to consecutive skeleton notes.
- Have the rhythm check require a free note between consecutive skeleton notes when the misses budget is 0.

**L2. Equal runs skip rests and count melisma slots.** `sung` drops rests before counting, so
`2 2 ~2 2 | 2 _2 ~4` (two notes, a breath, three more) reports "5 notes of the same length in a row". A syllable
held as `2 _2` counts as two equal notes. Counting melisma slots is defensible, since they are sung notes. The
rest case is a design choice: a breath usually ends the "recitation" feel the rule targets.

The "rated drafts rarely exceed 4" baseline (handbook, Style comment) was not measured by committed code, so it
is unclear which convention it used. On the saved runs both conventions give identical counts (p6), so nothing
observed depends on it yet. Repro: `p8_equal_run_across_rest.py`. Its first column of rhythms also trips the
unrelated downbeat rule; only the run message matters there.

Fix: decide, then either reset `run` on a rest or document that rests do not break a run. Commit the script that
measured the rated drafts.

**L3. The prompt and the messages state a stricter rule than the check enforces.** `limits()` says "every
chord's skeleton note needs its own note within a beat of the chord". It leaves out the 25 % budget and the
last-note rule, and "its own note" is wrong when two chords share a pitch: one note may serve both, in the
check and in `validate_surface`. Staying conservative is harmless, but it nudges the drafter toward denser
rhythms than needed.

The violation lists every chord with no candidate note ("no note near ..."). That stays a useful hint even when
those chords alone fit within the budget and the real cause is notes competing or the fixed last note. Wording
only.

**L4. The search is exponential in principle, but the earlier stages bound it.** `skeleton_unsingable` is a
backtracking search without memoisation. It learns about an infeasibility at the end of the line only after
trying every assignment for the chords before it. The plan allows at most 4 bars and the harmony at most 2
chords a bar, which caps a line at 8 chord points. The worst constructed case took 0.058 s (12/8, sixteenths,
rest over the last 3 chords), and 3000 random 8-point lines took at most 0.1 ms each. Past the harmony limit,
12 points took 0.044 s. Repro: `p2_search_blowup.py`. No action needed. A cheap guard would be to return early
when the number of chords with no candidate exceeds `allowed`.

## Checked and fine

- **Equivalence with `validate_surface`** (p1, `p1_bruteforce_vs_surface.py`). Over 3000 random lines (seed 1),
  every assignment of the skeleton's pitches to the note slots went through `validate_surface` itself, filtered
  to the "leaves its skeleton" and "skeleton's last note" messages. The probe found 0 mismatches. A pitch
  outside the skeleton set can never help those two rules, so enumerating over the skeleton set is complete.
  Several points agree between the two functions:
  - the candidate window (onset within a beat, or sounding at the chord onset);
  - one pitch per note, with sharing allowed when pitches match;
  - the floor of 25 % misses;
  - the last non-rest slot fixed to the last skeleton pitch;
  - rests excluded, melisma slots included;
  - `beat_eighths` of 3 for 6/8 and 12/8;
  - chord onsets with uneven splits such as 8/3.
- **Harmony and skeleton counts that differ.** Both functions `zip` chords against skeleton notes, so they
  truncate the same way. The budget, though, uses `len(points)` in the new check and `len(skel)` in the
  surface. The two can only differ if `validate_skeleton` were skipped, and its one-note-per-chord-per-bar
  rule makes them equal. Stages run strictly in order (`staged_run.run`), so the skeleton is fixed before the
  rhythm.
- **Deadlock with "same rhythm for same stress pattern".** That rule fires only for the same exact group.
  Same-group lines have identical chords (`validate_harmony`) and an identical skeleton (`validate_skeleton`),
  so the run check and the singability check give the same verdict on both lines. No deadlock.
- **The commit's claims about saved runs** (p6, `p6_saved_runs.py`):
  - ru_S1: 6 lines flagged for equal runs (7 to 11 in a row).
  - en_S1_surface_stall r1: line 6 flagged as unsingable ("no note near Cm at eighth 28"), plus line 3 for a run of 6.
  - en_S1_rhythm_stall: 5 lines flagged for runs.
- **Tests.** The changed test rhythm `2 2 2 4 _2 ~4` is needed: the old `2 2 2 6 ~4` misses both the G and the
  last C chord on line 2, 2 misses against a budget of 1. The two direct `skeleton_unsingable` assertions are
  correct by hand trace.

## Files written

- `exp_output/song_spec/review/subagent-review-rhythm.md` (this report)
- `exp_output/song_spec/review/progress-rhythm.md`
- `exp_output/song_spec/review/repro-rhythm/p1_bruteforce_vs_surface.py`
- `exp_output/song_spec/review/repro-rhythm/p2_search_blowup.py`
- `exp_output/song_spec/review/repro-rhythm/p3_rest_over_last_chord_passes.py`
- `exp_output/song_spec/review/repro-rhythm/p4_equal_run_feasibility.py`
- `exp_output/song_spec/review/repro-rhythm/p5_equal_run_32nds.py`
- `exp_output/song_spec/review/repro-rhythm/p6_saved_runs.py`
- `exp_output/song_spec/review/repro-rhythm/p7_singable_but_no_surface.py`
- `exp_output/song_spec/review/repro-rhythm/p8_equal_run_across_rest.py`
