# Review 2: the fix commits on electro-swing-profile (bfada0d..e33b230)

Correctness review of the 10 fix commits, read-only. Inputs: `findings.md` (the first review), `fix-report.md`, and
the design's *Builder check: rulings*. Probes for this round are in `probes2/`. Run each with
`uv run --no-project --with pytest --with pronouncing --with numpy --with music21 python -I -m pytest <probe> -q`.

## Verdict

Every first-round finding is fixed in the code, and the fixes are not just shaped to satisfy their probes. I found
no High or Medium findings. There are two Low findings: a remaining score_spec yardstick gap, and a cost increase
in the plan stage. Common practice is unchanged.

**Suite.** The full command with pedalboard and pyloudnorm gives 505 passed, 0 skipped (48 s).

**Common practice:**

- `git diff bfada0d..e33b230` is empty for `tests/music_spec/snapshots/`, `scripts/music_spec/style_regression.py`,
  `scripts/music_spec/abc_native.py` and `tests/music_spec/test_style_regression.py`.
- `python -m scripts.music_spec.style_regression` prints `identical`. It has to run without `-I`, because `-I`
  drops the cwd and `scripts` is not importable.

**First-round probes.** Run against e33b230, 11 pass and 1 fails. The failure is
`test_unknown_style_in_later_validators_raises_keyerror`, which fails by design: the fix raises ValueError, as the
fix report says.

## Findings

### Low: score_spec's cadence score still rejects a major tonic closing a minor key, which the validator accepts

`scripts/music_spec/score_spec.py:357`
(`tonic = final.root == spec.tonic and final.triad.endswith("m") == spec.minor`)

The fix made the approach style-aware (bII7, bVII7), and the stage validator keeps the minor-key exception: PAC in
a minor key accepts `maj` (I6, I6/9, Imaj7). The cadence score still requires the tonic's mode to equal the key's
mode.

Scenario: an electro draft in Cm ends `G7 | C6`. `validate_harmony` passes it, but the cadence score is 0.0. The
same draft ending on Cm scores 1.0. A staged-valid ending is therefore scored as no cadence at all, which biases
electro-vs-electro and electro-vs-common-practice comparisons for minor-key songs.

Fix: for a style whose `cadences["PAC"].qualities(minor)` contains `maj`, accept a major-quality tonic triad in a
minor key. Better still, test `chord_quality(final) in st.cadences[st.final].qualities(spec.minor)` whenever
`qualities` is not None. Common practice keeps the current test.

Probe: `probes2/test_minor_key_major_tonic_cadence.py`. The validator control passes. The cadence agreement test
fails now (1.0 vs 0.0).

### Low (performance): min_pushes multiplies the plan stage's cost on long, dense lines

`scripts/music_spec/staged.py:457-465` (min_pushes), called at `staged.py:186` for every line on every plan
attempt.

`min_pushes` calls `rhythm_feasible(..., m)` for m = 0, 1, 2, … until one succeeds. Each infeasible cap is an
exhaustive search, and the push count `pu` is part of the inner memo key, so even the feasible cap searches a
larger space.

Measured with electro_swing in 4/4, fresh caches:

| Line | Bars | Uncapped search | Capped searches | Total |
|---|---|---|---|---|
| `////x//xx///x//xx/xx//` | 3 | 2.0 s | caps 0, 1, 2 infeasible, then 3: 1.5 + 3.3 + 6.1 + 6.3 s | about 17 s |
| `///xx//xxxx////x/xx/xx/////x` | 4 | 4.9 s | cap 0 infeasible, then 1: 7.8 + 13.1 s | about 26 s |

Each line is paid once per distinct (pattern, bars) through the lru_cache. A run of retries that changes bar counts
pays again. The worst of 1,140 random 4/4 patterns took 28 s for one line.

Real lyrics are fine: all 418 (line, bars) cases of the committed lyric files take under 0.15 s each, 0.8 s in
total. So this only bites patter-like lines of 20 or more syllables, which electro-swing does invite.

Fix (any one of these):

- one search that returns the minimum push count directly: a DP over the same states with min-pushes as the value
  instead of a bool;
- or try caps upward only when the uncapped search found a rhythm with pushes. Return 0 at once when
  `rhythm_feasible(..., push_offsets=())` is True, because a pushless rhythm needs 0. Careful: this is not exact,
  because under a cap a held-over-the-beat syllable is a push.
- or binary-search m.

Correctness is not affected.

Probe: `probes2/test_min_pushes_cost.py`. It asserts that min_pushes costs at most twice the uncapped search plus
1 s. It fails now. It takes about 10 s to run.

## Info

- **Design table not updated for the new consumers.** `docs/superpowers/specs/2026-12-21-electro-swing-profile-design.md:69`
  lists `max_push_share` as used only by "rhythm". It is now also used by the plan stage (min_pushes) and score_spec
  (G6_pushes).
- **min_pushes is a lower bound only to the extent that the search is sufficient.** The search has a half-eighth
  grid, no melismas, rests of at most 4 eighths, notes of at most 8 eighths, and a first onset in the first 4
  eighths. A rhythm outside that space with fewer pushes would make the plan check over-count and reject a plan
  that a composer could satisfy. The fix report acknowledges this. I found no instance. Before this change, the
  same approximation could only make a line infeasible; now it can also make a song fail the cap.
- **The validators treat `style: null` differently.** `validate_plan` reports `"style": null` as an unknown style.
  `style_of` (now `get_style`) treats None as common practice in the other validators. staged_run never writes
  null, so this cannot happen in practice.

## Checked and found correct

- **Push plus melisma (Medium 1).**
  - validate_surface. `slots` excludes rests, so "the next note of any kind" really skips rests. A rest through the
    beat keeps the felt chord, and a test covers it. A melisma note at exactly the felt beat (`nxt_note == f`)
    correctly falls back to the onset, because the first note ends at the beat. When the syllable is the line's
    last slot, the next note is the next line's first syllable, which felt_position has already required to come
    after the beat.
  - Spec.felt_pitch_onsets. It works over `self.notes`, which is sorted, and ABC ties are merged in abc_native, so a
    push over a barline written as tied notes is one Note and keeps the felt chord.
  - harmony_scores. A melisma-led push with a weak onset leaves the strong set, which matches how common practice
    treats that note. The rhythm side (stress, weights, push count, G6) still counts the push.
- **Plan vs push cap (Medium 2).**
  - With `max_pushes=None`, the path is the old one: `p_` stays 0, the new last-syllable guard is skipped, and the
    memo keys differ only by a constant 0. The feasibility snapshot is identical.
  - The capped count `d + rest > push` is exactly felt_position's `next_onset > p + d`. Only one push candidate can
    be a beat, for offsets (1.0, 0.5) on a 4/4 grid.
  - Under a cap, a last syllable pushed inside the line is always pushed (the rest runs to the line end), so the
    guard at k == n-1 is right.
  - A push over the line end, onto the next line's downbeat, is not counted. That keeps min_pushes a lower bound.
  - The threshold (`> max_push_share + 1e-9` over all stressed syllables) matches validate_rhythm's.
- **G6_pushes.** It exists only when `st.push_offsets` is set, so common practice keeps its five gate keys. It is
  None when G1 fails (no stressed count), and the division is guarded. It counts the same pushes as validate_rhythm
  (felt_onsets, including the song-final rule). No other consumer enumerates gate keys by name:
  `report_tables.py` iterates them.
- **chord_tone_fit.**
  - For common practice, `st.chord_tones(c)` is `c.pcs` and `blue_pcs` is empty.
  - For electro, the extensions by quality and blue notes count only over T and D roles, with `role_needs_quality`.
    This is the same rule as validate_surface.
- **Cadence approach.** `other_dominants` = {1, 10} for electro and empty for common practice. It needs dom quality
  for those roots. V and IV are accepted as before.
- **Major-key tonic and the minor-key exception.**
  - `Cadence.qualities(minor)` gives {maj} in a major key for PAC and IAC, and the full set in a minor key. HC, PC
    and DC have no quality limit.
  - `chord_quality` maps C6, C6/9 and Cmaj7 to `maj`, and Cm7, Cm and Cm6 to non-`maj`.
  - The only direct `last_qualities` reader left is the `any(...)` guard in `style_limits`, which is fine.
  - For common practice, the brief line is skipped as before.
- **ø7.** `chord_quality` returns `hdim7` for m7b5, and the intervals 5 (11th) and 8 (b13) are right.
- **align --style.**
  - The precedence is `--style`, then the sidecar's `style`, then the `.lead` file's `style:` header, then common
    practice.
  - The style is read before the sidecar is rewritten, validated by get_style, and written back only when one was
    found.
  - `.lead` and `.lyrics.json` sit beside the `.abc`, as compose.py writes them.
  - The `.lead` regex needs `style:` at the line start. compose.py strips comments and leading spaces, so an
    indented `  style: x` header is read by compose and missed by align. This is cosmetic.
- **staged_run.**
  - `SONGS["common_practice"] is SONG`, and `prompt`, `run` and `--song` resolve None to `song_for(style)`.
  - `run` passes `song` through unchanged, so the default is resolved per prompt from the artifacts' style.
  - The common-practice brief is unchanged.
- **Song-final push.**
  - validate_rhythm uses `total` for the last line. validate_surface uses `line_len` for the last line. Spec uses
    `Spec.end` (the end of the last bar). align uses `spec.end`.
  - All of them cancel a push onto a beat at the song's end, by the strict `>`, and keep a push onto a beat inside
    the last bar.
- **phrase_check.** Weight and function are read at the same felt position. A melisma-led push cannot be a phrase's
  final note, so phrase_check's use of felt_onsets rather than felt_pitch_onsets does not matter there.

## Tests

Most new tests check real behaviour. They build lyrics and artifacts, check violations by text, compare scores
against a common-practice control, and read the rendered MIDI for the stabs (with a mutation check in the fix
report). Weak spots:

- `test_harmony_scores_judge_a_melisma_led_push_at_its_onset` asserts `es >= cp`. It catches the old bug, which
  scored lower, but would also pass if the note were dropped from scoring for some other reason.
- `test_song_final_push_inside_the_last_bar_still_counts` checks the staged half only through `felt_position`
  directly, not through validate_rhythm's new `total` argument. The Spec half is real.
- No test pins the minor-key major-tonic case in score_spec. That is finding 1.
- Nothing bounds min_pushes' cost. That is finding 2.

## Files

- `probes2/test_minor_key_major_tonic_cadence.py`: one test passes, one fails now.
- `probes2/test_min_pushes_cost.py`: fails now.
- Timing scripts, not committed, in the session scratchpad: `/tmp/claude-1000/s/252943243175/scratchpad/r2/`
  (`timing.py`, `timing2.py`, `timing3.py`, `timing4.py`).
