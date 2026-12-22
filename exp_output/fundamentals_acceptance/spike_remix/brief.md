# Spike brief: is part of the band's word cost just the final mix? (2026-12-22)

Question: if a band-guided jazz cover (D2, carved band without bass, `spike_carve_bass`) is separated and its vocal
raised in a remix, does recall reach voice-only (V1, 0.806) while the swing stays? Motivation:
`docs/research/2026-12-22-ace-cover-input-math.md`, *Combining the passes: result* (arm M lost 0.046 with V1's own
vocal).

CPU and harness only; no ACE. Reuse `exp_output/fundamentals_acceptance/spike_combine/scripts/make_mix.py` and
`separate_vocals.py` and the stems already separated there and in `spike_carve_bass/vocals/` (instrumental = take minus
separated vocal, as spike_combine did).

## Arms, seeds 1–8
- R0: the D2 take remixed from its own stems at 0 dB change. This is the separation round-trip control; it must score
  within 0.03 of stored D2 per seed median.
- R4: D2 vocal +4 dB over the D2 instrumental.
- R8: D2 vocal +8 dB.
- M4: V1 vocal over the D2 instrumental at the M level +4 dB.
Normalise each mix to the original take's peak. Harness v1.4 (`scripts/music_eval/uvrun.sh`), the jazz lyric file
`data/song_spec/lyrics/umka_jazz.ru.txt` as V1 used. Report recall, Whisper, skipped, kappa, mix swing, and paired
diffs against V1 and against D2 (copy `diagnosis_recall/paired/paired.py` here and add the arms).

## Pre-registered answers
(a) R4 or R8 reaches V1 (paired median diff ≥ −0.03) with mix swing ≥ 1.25: the band cost is mostly mixing, and the
recipe becomes carved band guide + vocal-forward remix; (b) recall rises but stays below V1: part mix, part ACE;
(c) no rise: the cost is in ACE's singing; (d) R0 fails its control: separation itself costs words, inconclusive;
(e) could not find out.

## Rules
- Time-box 1 h. The local GPU is free for the harness; do not start ComfyUI. Archive in this folder; progress.md,
  report.md. Keep scratch scripts. Do not change `scripts/`, drivers or lyric files. Audio git-ignored. Commit with
  `git add -- <paths>` then `git commit -m ... -- <paths>` (never `git add -A`, never `git stash`), ending
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; push. No subagents; never pkill or killall.
- Return: answer letter, per-arm medians, paired diffs, control result, commit, files outside commits, concerns.
