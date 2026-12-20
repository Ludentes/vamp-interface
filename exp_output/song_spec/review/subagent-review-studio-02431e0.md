---
status: live
topic: music-generation
---

# Review of commit 02431e0 (listening pack, YuE2 render, adherence, song form)

Reviewer: Claude subagent (Opus 5.5), 2026-12-20. Scope: `scripts/music_spec/adherence.py`, `listening_pack.py`, `yue2_render.py`, and the `repeat:` / instrumental-section changes in `compose.py`. Existing suite: 39 passed. Every finding below was confirmed by running code unless it is labelled *by reading*.

Repro scripts are in `exp_output/song_spec/review/repro-studio/`. Run them from the repo root with:
`uv run --no-project --with numpy --with librosa --with pronouncing python -I exp_output/song_spec/review/repro-studio/<script>.py`

## Summary table

| # | Severity | File:line | Finding |
|---|---|---|---|
| A1 | high | adherence.py:58-63, 71 | DTW cost is untransposed: an exact take sung 2 or more semitones off the spec key scores pitch 0.13-0.32 |
| A2 | high | adherence.py:62, 83 | coverage is counted over DTW path pairs, so a sparse vocal is reported as about 3x more covered than it is |
| A3 | medium | adherence.py:62, 69-75 | unconstrained DTW gives unrelated pitch material real credit: a chromatic run scores pitch 0.49 and coverage 1.0, and beats an exact take transposed by +2 |
| A4 | medium | adherence.py:76-77, 84 | timing fit is run on DTW path pairs; a perfectly linear take with an intro reports 2.35 s timing error |
| A5 | medium | adherence.py:100 (best_take score) | the take ranking uses pitch × coverage, so A1-A3 decide which take is "best" and which take is comped |
| L1 | medium | listening_pack.py:53 | "same register for all" is false: `transpose_to_range` only moves drafts that fall outside the range |
| L2 | medium | listening_pack.py:44-60 | the pack leaks its source: in the committed pack, duration alone separates the sources; KEY.json sits next to the WAVs |
| L3 | medium | listening_pack.py:44-46, 62-66 | rebuilding a pack wipes filled-in ratings.csv |
| L4 | low | listening_pack.py:53 | `transpose_to_range` can be `None`, and `render` then fails with TypeError |
| L5 | low | listening_pack.py:79 | "y" with an empty score records a rejection; a score of "4.5" crashes the whole approve run |
| L6 | low-med | listening_pack.py:39-41 | the approval is keyed on the path, not the content (*by reading*); a draft outside REPO crashes |
| Y1 | medium | yue2_render.py:72, 92-98 | the exit code is always 0: refusals, connection errors and failed prompts all exit 0 |
| Y2 | medium | yue2_render.py:83, 92 | a failed ComfyUI prompt is recorded as "no audio output", not as an error (*by reading*) |
| Y3 | low | yue2_render.py:73 | outputs collide across sources with the same stem (claude/en_A vs kimi/en_A under one --tag) |
| Y4 | low | yue2_render.py:66-76 | a lang-less stem or a draft outside REPO crashes before the try block, so no meta is written |
| C1 | medium | compose.py:74 | the `repeat:` barline guard never checks where the repeated section ends; a mid-bar end silently shifts every later section and chord |
| C2 | low | compose.py:71 | an unknown section name raises a bare StopIteration |
| C3 | low | compose.py:80-82 | (*by reading*) a repeat makes G1 fail unless the lyrics file also repeats the chorus; yue2_render sends unrepeated lyrics |

## adherence.py

### A1 (high): key transposition breaks the alignment. Docstring line 4-5 promises it is handled.
`align` (l.58-63) builds the DTW cost from `wrap(r - s)` on the *untransposed* pitches. The global shift is estimated afterwards (l.71), from the path that DTW already chose. A voiced/voiced pair that is k semitones apart costs `min(k, 3)`, while a voiced/unvoiced mismatch costs 1.5. So for any shift of 2 semitones or more, DTW prefers to misalign voiced frames with rests rather than pair them at the right pitch. The test only covers +12, where `wrap` is 0, which is why this was not caught.

Repro: `adherence_probes.py` runs the Silent Night reference sung exactly, then transposed:

| shift | pitch | coverage | timing |
|---|---|---|---|
| +1 | 1.000 | 1.0 | 0.00 s |
| +2 | 0.322 | 0.875 | 0.87 s |
| +3 | 0.254 | | |
| +5 | 0.126 | | |
| +7 | 0.126 | | 1.18 s (shift reported as +10) |

YuE2 does re-key: L1 shows the renders sit in different registers, and the docstring itself expects "another key". On those renders, a faithful take is scored as unfaithful.

Fix: estimate the shift before DTW. Either run DTW for each of the 12 pitch-class shifts and keep the cheapest, or take the argmax of the cross-correlation between the pitch-class histograms of ref and sung. Then build the cost from `wrap(r + shift - s)`. Keep the voiced/unvoiced penalty at or above the maximum pitch cost, so that DTW never prefers a voicing mismatch to a wrong note.

### A2 (high): coverage does not measure "share of the spec's sung time where the vocal is voiced"
l.83 averages "sung voiced" over path *pairs* in which ref is voiced. DTW's step set lets one sung frame pair with many ref frames, and the DTW cost actively seeks voiced sung frames. A few voiced frames therefore cover long stretches of the spec.

Repro (`adherence_probes.py`):
- a vocal voiced on only 13% of frames (each note's first 15%, correct pitch) gives coverage 0.407 and pitch 0.951;
- one voiced frame per note (3% voiced) gives coverage 0.431 and pitch 0.715;
- a chromatic run voiced 20% of the time gives coverage 0.662.

Silent input gives 0 for everything, which is correct. Near-silent input does not.

Fix: count on the spec's own time axis, once per frame. For each voiced ref frame, take the sung frames DTW mapped to it. Count the frame as covered only if a voiced sung frame is mapped to it and that sung frame is not already used by another ref frame. Alternatively, cap the measure with `min(1, voiced sung frames inside the aligned span / voiced ref frames)`. Add the staccato and one-frame cases as regression tests.

### A3 (medium): pitch credit for unrelated material
`librosa.sequence.dtw` runs with its default steps, no step weights and no band. A sung track that passes through every pitch class quickly lets DTW stall on whichever frame matches.

Repro (`adherence_probes.py`): a 2-frame chromatic run that has nothing to do with the song gives pitch 0.489, octave-free pitch 0.733 and coverage 1.0. Under `best_take` its score is 0.49, which beats the exact take transposed by +2 (0.28) and by +5. Its timing error (5.6 s) is the only sign that something is wrong, and timing is not used in the ranking.

Fix: add a Sakoe-Chiba band or step weights (`weights_mul`) that penalise long horizontal and vertical runs. Alternatively, align at the note level: segment the sung track into notes and run DTW over note sequences. Report the run-length of stalls as a diagnostic.

### A4 (medium): the timing fit is not meaningful on raw path pairs
l.76 runs `polyfit` over every path pair. Stalls (vertical or horizontal runs) dominate the fit. Rest regions are included even though any alignment there is arbitrary.

Repro: the exact melody at 0.5x tempo after a 20 s silent intro is a perfectly linear map. It reports timing 2.35 s and tempo 2.24. The intro frames all pair with ref frame 0, so they bend the fit.

Fix: fit only on pairs where both frames are voiced and the path is advancing diagonally, ideally one pair per spec note onset (the first sung frame matched to each note's first frame). Use a robust fit (Theil-Sen or a RANSAC line). Compute the residual on the same subset.

### A5 (medium): best take and comp inherit A1-A3
`score = pitch * coverage` (main, about l.100). Because of A1-A3, a fragmentary staccato take (0.95 × 0.41 = 0.39) and an unrelated chromatic take (0.49) both outrank a perfect take in another key (+2: 0.28). Per-phrase comp picks have the same problem. Also, when the sidecar does not match the notes, every `note.line` is -1, so `lines` and `comp` come out empty with no warning. Fix the measures first. After that, consider adding a timing term, and warn when `lines` is empty.

### Other observations (adherence)
- Memory (low): a 3-minute spec against a 240 s render needs a 7751 × 10335 cost matrix, with a peak RSS of 2.6 GB and 8 s (`adherence_memory.py`). This is acceptable on this box, but a band (A3) would cut it as well.
- `spec_track` raises on a spec with no notes (`max()` of an empty sequence). Low.

## listening_pack.py

### L1 (medium): register is not equalised (l.53)
`score_spec` returns `transpose_to_range = 0` for every draft that is already inside A3-A5. Only out-of-range drafts move, and those are pinned to the edge of the range.

Repro (`listening_pack_probes.py`, first block):
- after transposition, every Claude and Kimi draft has transpose 0, with median pitches from 67 to 72;
- every yue2 draft is transposed down so that its top note is exactly 81 (A5), the ceiling of the range;
- medians therefore range from 67 to 76, and "highest note = A5" is a tell for the yue2 drafts.

Fix: for every draft, transpose so that its median (or mean) pitch lands on one fixed target, for example MIDI 69, then clamp it into range. Report which drafts could not be fitted.

### L2 (medium): blindness leaks
- **Duration.** In the committed pack `winners-2026-12-20`, the WAV durations by source are Claude 59.2/59.2 s, Kimi 69.6/73.0 s and yue2 93.3-100.5 s. Length alone identifies the source of all eight files. bpm and key also vary by source; that is inherent to the material, but it is worth noting.
- **KEY.json** is written into the same folder as the WAVs and ratings.csv (pack listing: `KEY.json, L01.wav, L02.wav, ratings.csv`). Being gitignored does not hide it from a rater who opens the folder.
- The default `--seed 0` makes the shuffle reproducible from the input order (low).

Fix: write KEY.json to a sibling folder that is not shared, for example `listening/<pack>.key/`. Pad each preview to a common length or trim it to a fixed excerpt (for example the first N bars, or 60 s with a fade). Make the seed random by default and record it inside the key file.

### L3 (medium): rebuilding wipes the ratings (l.44-66)
`build` overwrites `ratings.csv` unconditionally (`mkdir(exist_ok=True)`). It also leaves stale `L0x.wav` files behind when the new pack has fewer drafts.

Repro: `listening_pack_probes.py`, block "rebuilding the same pack name": rows `['L01','y','',''], ['L02','Y ',' 4 ','']` become empty.

Fix: refuse to build when ratings.csv already holds any decision, unless `--force` is passed, or always build into a fresh directory.

### L4 (low): a `None` transpose crashes `build`
A draft whose range is wider than 24 semitones gets `transpose_to_range = None`. `.get(..., 0)` returns `None`, not the default, and `render` then raises `TypeError: unsupported operand type(s) for +: 'int' and 'NoneType'` (repro, second block). Fix: `score(spec).get("transpose_to_range") or 0`, or exclude such drafts with a message.

### L5 (low): rating parsing (l.79)
- "y" with an empty score is stored as `{"approved": false, "score": 0}`. An explicit yes is silently recorded as a rejection, when it is really undecided.
- A score of "4.5" raises `ValueError`, which aborts the whole approve run (nothing is written; at least that is atomic).

Repro: `listening_pack_probes.py`. Fix: treat a "y" with no score as undecided and report it. Parse the score with `float`, or reject it with a message naming the row.

### L6 (low-medium): what the gate keys on
- (*by reading*) Approvals are keyed by repo-relative path only. If the `.lead` is edited and recompiled after approval, the changed `.abc` is still "approved", so the gate can be bypassed without anyone noticing. Fix: store a sha256 of the `.abc` (and of the sidecar) in the approval record, and have `is_approved` compare it.
- A draft outside REPO makes `is_approved` raise `ValueError: ... is not in the subpath of ...` (repro). `build` raises the same way at l.59, after it has already written a WAV. Fix: catch the error and treat the draft as unapproved, or key outside drafts by absolute path.

## yue2_render.py

### Y1 (medium): failures are invisible to callers (l.72, 98)
`main` always returns 0.

Repro (`yue2_render_probes.py`):
- all drafts unapproved and no `--unapproved`: exit 0, no files, no meta;
- server refused the connection: exit 0 (the meta does record `error: URLError(...)`).

A batch script or a `&&` chain cannot tell that nothing was rendered. Refused drafts also leave no meta, so the render dir has no record of the refusal. The refusal message prints only `d.name` (`en_A.abc`), which is ambiguous between the claude and kimi drafts.

Fix: return non-zero if any draft was refused or did not end in "success". Write a meta with `status: "refused: not approved"`. Print the repo-relative path.

### Y2 (medium, *by reading*): a ComfyUI error looks like an empty success (l.83, 92)
On a failed prompt, ComfyUI's history has `status: {"status_str": "error", "completed": false, ...}`. `completed is not None` is true, so the loop exits; `outputs` is empty, and the status becomes "no audio output". The exception text is still in `meta["history"]`, but the status line hides it.

Fix: check `status_str`. On "error", set `status = "error: " + <execution_error message>`. A failed or empty run also leaves any earlier `<name>.flac` in place next to a meta that now says it failed; delete or rename the stale file first.

### Y3 (low): name collision (l.73)
Output names are `f"{tag}_{d.stem}"`, so `claude/en_A.abc` and `kimi/en_A.abc` in one call with one `--tag` both write `t_en_A.flac` and `t_en_A.meta.json`, and the second overwrites the first (repro). The committed renders avoided this by giving each source its own tag. Fix: include the parent directory name, or refuse duplicate names within a run.

### Y4 (low): errors outside the try block (l.66-76)
`lang = d.stem.split("_")[0]` assumes `<lang>_...`. A draft named `song.abc` raises `FileNotFoundError` for `umka.song.txt`, and an unknown lang raises `KeyError` on `STYLE`. `d.relative_to(REPO)` raises for drafts outside REPO. All of these happen before the try block, so they abort the whole batch and write no meta, which contradicts the "recorded, never skipped" comment. (Repro: `yue2_render_probes.py`.) Fix: validate up front, or move the per-draft preparation inside the try block.

Also noted, not a bug: the lyrics sent to YuE2 always come from `umka.<lang>.txt`, not from the draft's own sidecar `lyrics` path. `max_duration` is fixed at 240 s, so a song made longer with `repeat:` could be truncated.

## compose.py (`repeat:` and instrumental sections)

### C1 (medium): the repeated section's end is not checked against a barline (l.74)
The guard checks that the section *starts* on a barline (`events[:e0]`) and that the *current* position is on one. It never checks `events[:e1]`, the section's end.

Failing scenario: a chorus whose last note is a pickup into the next section (`e:E4:2`, so `% bridge` starts mid-bar). With `repeat: chorus` after the bridge, 2.25 bars of events but 3 chord entries are copied. Nothing raises. Every later note and chord is then off: the outro's notes start at beat 33, while its section label and its chords are placed from beat 32 / bar 8, and the repeated chorus's first note sits under the bridge's `G` instead of `Am`.

Repro: `compose_repeat_probes.py`, case A2. Its output: `chords ... (24.0,'G'),(28.0,'Am')...`; `notes ... (24.0,69)...(33.0,60)`; `sections ... (32.0,'outro')`.

Part of the drift predates this commit (chord entries are counted per bar, so a section that ends mid-bar already shares a chord entry), but `repeat:` copies `chords[c0:c1]` by entry count and so turns that into a silent shift.

Fix: also require `sum(units of events[:e1]) % bar_units == 0`. Require the section's chord-entry count to equal its bar count, `(units of events[e0:e1]) / bar_units`, and raise otherwise.

### C2 (low): unknown section name (l.71)
`repeat: chrous` raises a bare `StopIteration()` with no message (repro case B). Fix: `next(..., None)`, then raise `ValueError(f"repeat: no earlier section {name!r}; have {names}")`.

### C3 (low, *by reading*): lyrics and repeats
Line numbering, the line remap and the sidecar lines are correct (test case E and the commit's own test: `['a b','c d','c d']`). However, score_spec's G1 requires the sung syllables to equal the lyrics file syllable for syllable, so a `repeat:` draft passes G1 only if the lyrics file writes the repeated chorus out in full. Neither the compose docstring nor the error messages mention this. In addition, `yue2_render` sends `plain_lyrics(umka.<lang>.txt)` and not the sidecar, so YuE2 receives lyrics with the chorus once and ABC with the chorus twice, unless the lyrics file repeats it. Fix: document the requirement, or generate the plain lyrics for YuE2 from the sidecar lines.

Checked and fine:
- Instrumental intro (rests plus chords) parses correctly (commit test).
- Line indices after a repeat continue correctly for later lyric lines.
- Section offsets are correct when the repeated section is bar-aligned.

## Files written
- `exp_output/song_spec/review/repro-studio/adherence_probes.py`
- `exp_output/song_spec/review/repro-studio/adherence_memory.py`
- `exp_output/song_spec/review/repro-studio/compose_repeat_probes.py`
- `exp_output/song_spec/review/repro-studio/listening_pack_probes.py`
- `exp_output/song_spec/review/repro-studio/yue2_render_probes.py`
- `exp_output/song_spec/review/repro-studio/tmp32wgk3m4/` and `tmpmle49ozp/`: scratch output of the probes (a 2-WAV test pack, approvals.json, an error meta). Kept as their artefacts; safe to delete.
- `exp_output/song_spec/review/progress-studio.md`
- `exp_output/song_spec/review/subagent-review-studio-02431e0.md` (this report)
