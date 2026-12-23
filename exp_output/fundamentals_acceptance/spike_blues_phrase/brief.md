# Spike brief: blues with a 2-bar vocal phrase and a 2-bar fill (2026-12-23)

Question: does the blues keep its words in ACE covers when each 4-bar line is sung over about 2 bars, followed by an
instrumental fill of about 2 bars (the usual blues call and response), instead of being stretched over all 4 bars?

Background, read first: `docs/research/2026-12-22-ace-cover-input-math.md`, sections *Blues words* and *Blues re-drafted
faster*; `exp_output/fundamentals_acceptance/spike_blues_words/report.md` and `.../spike_blues_tempo/report.md`.
At 60 bpm a line is sung over 16 s (0.72 notes/s) and recall is 0.51. At 90 bpm (10.7 s, 1.08 notes/s) it is 0.69 with
1 skipped line. Tempo alone falls short; this tests density at the same words.

## The draft
Copy `data/song_spec/drafts/fundamentals/blues_ru_a1.lead` into `drafts/` here and rewrite the rhythm only. The
format's durations are eighths, 32 per line:
- the syllables of each line fill about the first 16–18 eighths, and the rest of the line is rest;
- same words, same chords, same pitch per syllable (a held extra note may be dropped), lines 1 and 2 of a stanza alike;
- stressed syllables on beats, the line's longest note on its last stressed syllable; no syllable shorter than an eighth.
Compile and check it the way the acceptance draft was (`exp_output/fundamentals_acceptance/blues/report.md`): the
composer's stage validators, stress fit, and `phrase_check`. If a validator refuses the long rests or an early cadence,
do not change `scripts/`. Adjust within the rules above; if it still refuses, record the exact message and whether the
build can go on without it. Such a refusal is a finding: the composer cannot write this standard blues phrasing yet.

## Arms (K=3, 8 production seeds, all on the local 5090)
- P60, P76, P90: the new draft at 60, 76 and 90 bpm, nothing else changed between them.
- T90L: the existing T90 guide of `spike_blues_tempo`, covers re-made locally, as the same-box reference (the stored T90
  covers came from the shard, and the two boxes do not give identical takes). Expect a median near 0.688; if it differs
  by more than 0.05, report it before trusting the comparison.
Build with `spike_blues_tempo/scripts/build_tempo_guide.sh` adapted to this folder: Awata pexp60fixvib, transpose +1,
voice-only guide (`--acc none`).
Cover settings come from `docs/guides/ace-cover-production-recipe.md`; read it and use its values. Song-specific:
caption `blues_shuffle` with its bpm following the guide, and lyrics `data/song_spec/lyrics/umka_blues.ru.txt`.
Driver: `exp_output/fundamentals_acceptance/scripts/run_cover.py`, called as `spike_blues_tempo/scripts/run_all_arms.sh`
called the remote one.

## Measure
Harness v1.4 with each arm's own score MIDI. Per arm: recall, Whisper recall, skipped lines, kappa, ACE coverage, mix
swing, seconds from first to last sung note per line, notes per second within that span, and ACE path frames per line.
Compare seed-paired with T90L (exact sign-flip test). Three arms against one reference is three tests: give raw p-values
and say so. Also check the fills: does ACE sing extra words or wordless vocals there? Report the ASR words and the
separated vocal's level inside the fill windows, against the sung windows.

## Pre-registered answers
(a) an arm reaches recall median ≥ 0.75 with median 0 skipped lines: phrasing is the fix, and the slowest passing tempo
is the candidate; (b) better than T90L but under the bar; (c) no better than T90L: density within the phrase is not the
lever; (d) words pass but the fills get sung over, so it needs a further fix; (e) could not find out.

## Rules
- Time-box 2.5 h. ComfyUI under `systemd-run --user --scope -p MemoryMax=32G` with `--cache-none`, port 8244. Stop only
  the PID you started; never pkill or killall.
- Archive everything in `exp_output/fundamentals_acceptance/spike_blues_phrase/`: progress.md after each milestone,
  report.md, every scratch script. Do not change `scripts/`, the original draft, original drivers or lyric files.
- Audio is git-ignored; never `git add -f`. Commit with `git add -- <paths>`, then `git commit -m ... -- <paths>`
  (never `git add -A`, never `git stash`), message ending `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`; push.
- No subagents. Return: the answer letter, per-arm medians, paired diffs, line timing, the fill check, validator
  refusals, commit, files outside commits, concerns.
