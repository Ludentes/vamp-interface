# Why the voice-only blues covers lose words (spike_blues_words, 2026-12-22)

Answer: **(b), with (a) as a smaller second part. The loss is inside ACE, and it is the slow syllable rate of the blues
guide (0.72 notes/s, 16 s per line) that ACE cannot follow.** One-factor arm on the shard: the same guide played 1.5x
faster (90 bpm, 1.08 notes/s) lifts recall median 0.509 -> 0.741, skipped 2 -> 0, all 8 seeds better (p 0.008). The bar
(median >= 0.75) is missed by 0.009. The caption (CAP arm) does nothing (0.509 -> 0.500).

## Phase 1: where the words go (CPU, no ACE)

Method (`scripts/phase1.py`, `agg1-5.py`): each score line's own time window (from the build's `score.json`, shift 4.0 s) is cut
from the guide and from the Kim-separated vocal of each of the 8 covers, and read by GigaAM and Whisper. Words are checked per
line, so repeated AAB lines cannot be mis-aligned. Tables: `results/p1_blues.md` (per line, per word, groups), `p1_blues_exact.md`
(exact keep per word and loss decomposition), `p1_blues_aas.md` (ACE's own alignment), `p1_decomp.md`, jazz twins `p1_jazz*.md`.

Per-line recall (exact, GigaAM, mean over 8 seeds; guide GigaAM / guide Whisper in brackets; 7/7/6/7/7/6/5/5/6 words):

| line | text | guide GigaAM / Whisper | covers GigaAM / Whisper |
|---|---|---|---|
| 1 | пять пультов на столе а толку нет | 0.14 / 1.00 | 0.09 / 0.05 |
| 2 | (same) | 0.29 / 1.00 | 0.09 / 0.20 |
| 3 | свет климат киоски теперь один планшет | 1.00 / 1.00 | 0.85 / 0.88 |
| 4 | по залам с флешкой бегу ноги гудят | 0.71 / 0.71 | 0.45 / 0.46 |
| 5 | (same) | 0.43 / 0.29 | 0.43 / 0.30 |
| 6 | нажал и на киоски ролики летят | 0.33 / 1.00 | 0.38 / 0.54 |
| 7 | киоск зависает никто не знает | 1.00 / 1.00 | 0.95 / 1.00 |
| 8 | (same) | 1.00 / 1.00 | 0.90 / 0.97 |
| 9 | а умка знает какой не отвечает | 0.50 / 0.83 | 0.83 / 0.96 |

Whole song, windowed exact: guide GigaAM 0.571 (harness 0.554), guide Whisper 0.857; covers GigaAM 0.518, Whisper 0.558.
Lines 1-2 hold 14 of 56 tokens and carry 47 % of the cover loss (0.23 of 0.48); lines 4-6 carry another 43 %; lines 3, 7, 8, 9 are fine.

Candidates:

- **(c) measurement artefact: rejected as the main cause, small contribution.** Per-line-window exact recall, summed over lines:
  median 0.545 against the harness's 0.49 (per-seed gap -0.02..+0.09, mean +0.04). So the repeated-line alignment costs the
  harness at most about 0.05 (the merged-line re-score of the earlier spike, 0.595, counted a repeat once and so was generous).
  The same lines 1-2 are about 0 in the harness's own per-line tables of every blues cover (`per_line_misses.md`). The fuzzy (sim >= 0.6)
  window recall is 0.66, i.e. 0.12 of the exact loss is near-misses (пульто, настали), not missing sound.
- **(d) lyric/melody fit: rejected for blues.** 37 polysyllabic words: all 37 stressed notes sit on a beat (22 on beat 1 or 3), 35 of 37 are the
  word's longest note, 1 is both weak-beat and short (`agg5.py`). Syllables per note: one per note, no crowding; the problem is the opposite, too few.
- **Holds, melismas, line ends, pickups: no clean pattern.** Words by cover keep rate (GigaAM): line-final 0.71, first 0.68, mid 0.62;
  melisma words 0.34 (n=4, melisma words also lowest in the guide, 0.50); duration >= 2 s 0.69, 1-2 s 0.56, < 1 s 0.54; 1 syllable 0.46,
  2 syllables 0.71, 3+ 0.79. Correlation of cover keep rate with duration 0.19, with longest note 0.01, with level (rms) 0.21, with
  3-8 kHz share -0.03 (n=54 words). Lines 7-8 hold 4 s notes and keep every word, so a long hold alone does not lose words.
  Voice level and consonant energy: lost-in-guide words are 1.6 dB quieter (-15.5 vs -13.9 dB) with the same 3-8 kHz share
  (-24.7 vs -24.2 dB); the function-word pickups (на, а, и, по; 0.33 s) are the weak ones in the guide (kept 0.29).
- **(a) the guide's singing is unclear: partly.** GigaAM (acoustic CTC, no language prior) reads the guide at 0.571 exact: 15 of 54 words
  are lost in it, mostly run-together phrases ("на столе а толку" is read "настали оттолку"). But Whisper reads the same guide at
  0.857 and gets lines 1, 2 and 6 completely. The covers echo the mush ("насталито куне", "отстали от окуле").
  For jazz the picture is the reverse: guide GigaAM 0.61 / Whisper 0.52 (wide windows), covers 0.71 / 0.68, so the jazz covers are at least as clear as
  their guide (jazz is limited by the guide, blues is not). Blues covers lose 0.30 against what a language-model ASR hears in the guide.
- **(b) ACE loses words the guide has: yes, the main part.** Of the 56 lyric tokens, 50 are readable in the guide by at least one ASR; the covers
  keep only 0.53 of them. ACE's own lyric alignment (`aas`, 72 line-takes) tracks it: line 1 gets 2 path frames and a span 0.2-30.4 s,
  line 2 gets 40 frames (30.4-35.4 s) against 98 / 76 for jazz line 1 / 2 (`p1_*_aas.md`). Correlation of path frames with the
  line's ASR coverage 0.79 (jazz: none; all jazz lines have 53-100 frames). A line whose path has < 20 frames is read at 0.16, others at 0.74.
- **(e) could not find out: no.**

Why the speed: blues is 0.72 notes/s with 16 s per 7-10 syllable line (`diagnosis_recall/syllable_rate.py`: v3b 1.12, modal 1.41, jazz 1.27).
Lines 1-2 have the fewest syllables (10 incl. pickups) with the longest holds ("толку" 4 s, "нет" 3 s after a 0.33 s pickup) in the
song, and they are where ACE's attention does not lock. This is a reading of the evidence, not proven by Phase 1 alone: the arm below tests it.

## Phase 2: GPU on the shard (192.168.87.25:8188), K=3, 8 seeds, paired by seed

Arms were written into `progress.md` with predictions before running. Same guide, lyrics (`lyrics/umka_blues.ru.txt`, identical to
`data/song_spec/lyrics/umka_blues.ru.txt`), acute, cs 1.0, noise start 3, blues_shuffle caption unless stated. Baseline re-made on the shard.

| arm | recall per seed | median | Whisper median | skipped median | aas coverage median |
|---|---|---|---|---|---|
| B0 shard baseline | .41 .54 .48 .41 .45 .59 .57 .55 | 0.509 | 0.545 | 2 | 0.885 |
| FAST (guide x1.5, 90 bpm) | .75 .80 .71 .55 .73 .61 .79 .77 | **0.741** | 0.696 | **0** | 0.946 |
| CAP (neutral_dry caption) | .43 .57 .50 .36 .50 .55 .61 .48 | 0.500 | 0.518 | 2 | 0.908 |
| local vocal-only (earlier spike) | .39 .48 .46 .36 .52 .55 .55 .50 | 0.491 | 0.527 | 2 | 0.901 |

Seed-paired against B0 (`results/paired.md`, `scripts/paired.py`): FAST +0.224 median (+0.214 mean), 8 / 0 seeds better, sign-flip p 0.008;
CAP +0.018 median, 5 / 3, p 1.0. The shard baseline reproduces the local one (0.509 vs 0.491; per-seed diff median 0.026, local lower 7 of 8 - a small cross-box drift).
Predictions: baseline 0.49 (hit), FAST >= 0.70 if density is the cause (hit, 0.741, bar 0.75 missed by 0.009), CAP 0.55-0.60 (miss, 0.50: no effect).

Per line (harness's own alignment, GigaAM, median over seeds; `results/perline_arms.md`): lines 1 / 2 go 0.14 / 0.14 -> 0.64 / 0.71, skipped seeds on those lines
6 and 7 of 8 -> 1 and 1 of 8; lines 4-6 0.57-0.67 -> 0.71-0.79. CAP leaves lines 1-2 at 0.14.

Caveats: FAST is a diagnosis arm, not a product fix: it changes tempo (60 -> 90 bpm; the caption's bpm follows) and the guide is a pitch-kept
time stretch (ffmpeg atempo) of the same voice, so a real fix is a denser/faster blues score or another way to put 1 syllable per second into ACE, then a check of
the groove. Kappa 0.36 for FAST is not a melody result: the score MIDI scored against is the original 60 bpm one. Cover seeds on one arm share a box; FAST and CAP seeds are not
repeated beyond the 8.

## Files

- `progress.md`, `report.md`, `brief.md`.
- `scripts/`: `separate.py` (Kim vocals), `phase1.py` (per-line-window ASR, features), `agg1.py`-`agg5.py` (tables), `run_remote_spike.py`, `run_arm.sh`, `run_all_arms.sh`
  (shard arms), `paired.py`, `perline_arms.py`.
- `results/`: `p1_blues.json/.md`, `p1_blues_exact.md`, `p1_blues_aas.md`, `p1_jazz*.json/.md`, `p1_decomp.md`, `paired.md`, `perline_arms.md`, `harness/` (24 harness JSON+md), `batch_*.csv`.
- `guides/blues_fast15.json` (stretched guide JSON), `takes/`, `aas/` JSON, `logs/`. Git-ignored: `audio/cover/` (24 covers), `vocals/` (separated vocals), `guides/*.flac`, `aas/*.npz`.
