# Spike brief: why does the voice-only blues guide lose words? (2026-12-22)

Context: `exp_output/fundamentals_acceptance/spike_thin_band/report.md`, *Part 3: blues*. With the voice-only guide
(`--acc none`, K=3, 8 seeds) blues covers reach median recall 0.49 (0.36–0.55), with 2 lines skipped, kappa 0.48. The
guide itself scores only 0.554 with 2 lines skipped. Jazz voice-only reaches 0.81 and modal 0.95. Blues is 60 bpm, AAB
lines, long held syllables; caption `blues_shuffle`. Its band is not the cause: code disturbance is the lowest of four
songs (`docs/research/2026-12-22-ace-cover-input-math.md`, *Results across songs*).

## Phase 1, CPU and harness (no ACE)
Find where the words go missing, per line and per word, in the guide and in the 8 covers:
- per-line recall of the guide and of each cover; which lines are skipped; whether lost words sit on long holds,
  melismas, line ends, repeated AAB lines, or fast pickups;
- syllable durations and the voice's level and consonant energy (3–8 kHz) on lost against kept words in the guide;
- whether the harness's own alignment fails on repeated AAB lines (merged-line recall was 0.595);
- the same per-word statistics for the jazz V1 guide, as the working comparison.
Candidate causes, enumerated before looking: (a) the guide's singing of some words is unclear (synth, holds or
melisma); (b) the cover loses words the guide has clearly (ACE side, for example the slow tempo or the caption);
(c) a measurement artefact (AAB repeats, alignment); (d) the lyric/melody fit (stress on weak beats, too many
syllables per note); (e) could not find out. Report which hold, with numbers.

## Phase 2, GPU on the shard (only if Phase 1 points at a fixable cause)
At most two one-factor arms, K=3, 8 seeds, on the shard (`exp_output/fundamentals_acceptance/scripts/run_cover_remote.py
--server 192.168.87.25:8188`, same arguments as run_cover.py; see `exp_output/fundamentals_acceptance/shard_smoke/README.md`).
All 8 seeds of an arm on the shard. Before the arms, re-make the voice-only blues baseline for all 8 seeds on the shard
as the paired reference (the cross-box takes are not identical). Examples of a fixable cause and its arm: a guide
re-render that shortens holds or changes the synth vowel (guide.py options only, no code change under `scripts/`); a
caption without the slow-blues words; an `ace_lyrics` mode. Write the arm and its predicted result into progress.md
before running it. Compare seed-paired (`exp_output/fundamentals_acceptance/diagnosis_recall/paired/paired.py`, copy
into this folder and add the arms). The bar: recall median ≥ 0.75 with 0 skipped.

## Settings (copied from docs/guides/ace-cover-production-recipe.md, 2026-12-22)
- Register: the existing acceptance build (`--tessitura 67`, no sung note below E4; transposition +5 per
  `exp_output/fundamentals_acceptance/transpose_choice.md`).
- Swing in the guide from the score feel (`--acc texture`); measure swing of guide and covers.
- Noised start K=3 (`--noise-start 3`); 8 production seeds; rank with `exp_output/ace_ru_cover/scripts/picks.py`.
- cs 1.0; `--lyric-mode acute`; ACE time signature "4"; caption: the jazz acceptance caption in
  `exp_output/final_v3/scripts/ace_common.py`, unchanged.
- RU guide voice Awata pexp60fixvib. Lyrics: `data/song_spec/lyrics/umka_jazz.ru.txt` (stress fixed in f5dd1666) — use it
  the same way the earlier spikes used their scratch copy; note in the report if it differs from what they used.
- Scoring: harness v1.4 via `scripts/music_eval/uvrun.sh`; full songs only; score the guide too; ACE aas coverage per take.

## Rules
- Time-box 2.5 h. Do not start a local ComfyUI: the local 5090 is in use by another run. Generation goes to the shard
  only; the harness (scripts/music_eval/uvrun.sh) runs locally with the GPU visible. Do not restart or reconfigure the
  shard's service.
- Archive in `exp_output/fundamentals_acceptance/spike_blues_words/`; progress.md after each milestone; report.md with
  the per-line tables and the answer letter. Keep every scratch script. Do not change `scripts/`, any original driver
  or any lyric file. Audio git-ignored. Commit with `git add -- <paths>` then `git commit -m ... -- <paths>` (never
  `git add -A`, never `git stash`), message ending `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; push.
- No subagents. Never pkill or killall. Return: the answer letter with numbers, any GPU arms with paired results,
  commit, files outside commits, concerns.
