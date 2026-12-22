# Blues re-drafted faster through the pipeline (spike_blues_tempo, 2026-12-22)

Answer: **(b), borderline.** T90 (90 bpm, re-drafted and built through score, Awata guide, `--acc none`) reaches recall median
**0.688** with 1 skipped line (median): +0.197 over the shard baseline B0 (8/0 seeds, p 0.008), and statistically level with the
time-stretched FAST arm (0.741; paired -0.035, 3/4 seeds, p 0.70). It is just under the (b) band (0.70-0.75) and well under bar (a)
(0.75, 0 skipped). It is not (c): a re-drafted tempo does about what the stretch did. T76 sits between: 0.589, 2 skipped.

Setup: `drafts/blues_t90.lead`, `blues_t76.lead` = the original `.lead` with only `bpm:` changed (composed with `scripts.music_spec.compose`;
the blues style accepted both, `bpm_range` 50-140). Build = `exp_output/fundamentals_acceptance/scripts/build_guide.sh` adapted
(`scripts/build_tempo_guide.sh`): `--tempo flat --transpose 1`, `cfg_ru_pexp60fix.json`, vibrato pass, Awata pexp60fixvib, guide `--acc none`, full-length copy.
Covers on the shard 192.168.87.25:8188 (all 16 there), K=3, 8 seeds, cs 1.0, acute, caption blues_shuffle, lyrics `umka_blues.ru.txt`
(identical to `data/song_spec/lyrics/umka_blues.ru.txt`; the jazz lyric file named in the brief is not this song's lyrics, the blues
spikes used the blues file, so did this). Scoring: harness v1.4 locally via `scripts/music_eval/uvrun.sh` (`score.py`), each arm against its own score MIDI.
B0 and FAST are the `spike_blues_words` results, unchanged.

## Results (`results/paired.md`)

| arm | recall per seed | recall median | Whisper median | skipped median | kappa median | aas coverage median | mix swing median (covers) |
|---|---|---|---|---|---|---|---|
| B0 60 bpm (ref) | .41 .54 .48 .41 .45 .59 .57 .55 | 0.509 | 0.545 | 2 | 0.51 | 0.885 | not measured |
| FAST stretch x1.5 | .75 .80 .71 .55 .73 .61 .79 .77 | 0.741 | 0.696 | 0 | 0.36 (score is the 60 bpm one) | 0.946 | not measured |
| **T90** | .68 .70 .71 .68 .61 .75 .64 .80 | **0.688** | 0.634 | 1 | 0.56 | 0.946 | 1.16 |
| **T76** | .54 .59 .57 .59 .70 .68 .55 .66 | **0.589** | 0.535 | 2 | 0.49 | 0.879 | 1.10 |

Paired by seed against B0: T90 +0.197 median (+0.197 mean), 8/0, p 0.008; T76 +0.099 (+0.109), 7/1, p 0.016. Against FAST: T90 -0.035 (3/4, p 0.70),
T76 -0.125 (2/6, p 0.055). Kappa is real for the T arms (their own MIDI); T90 0.56 is above B0.

Per line (`results/perline_all.md`; GigaAM coverage median over seeds, skipped seeds of 8, ACE path frames):

| line | B0 | FAST | T90 | T76 | skipped seeds B0/FAST/T90/T76 | path frames B0/FAST/T90/T76 |
|---|---|---|---|---|---|---|
| 1 | 0.14 | 0.64 | 0.79 | 0.29 | 6/1/1/5 | 2/85/84/2 |
| 2 | 0.14 | 0.71 | 0.36 | 0.29 | 7/1/4/6 | 50/112/110/42 |
| 4 | 0.57 | 0.79 | 0.86 | 0.86 | 0/0/0/1 | 69/82/79/76 |
| 5 | 0.64 | 0.71 | 0.71 | 0.86 | 2/1/0/0 | 104/92/82/79 |
| 6 | 0.67 | 0.75 | 0.67 | 0.83 | 2/0/1/0 | 178/130/130/153 |

Lines 3 and 7-9 are 0.92-1.00 in every arm. Mean of lines 1-2 / lines 4-6: B0 0.14 / 0.68, FAST 0.64 / 0.78, T90 0.57 / 0.75, T76 0.29 / 0.84.
Line 1 locks in T90 exactly as in FAST (84 vs 85 frames); line 2 is T90's weak spot (0.36, 4 of 8 seeds skip it). T76 repeats B0's line-1 failure (2 path frames)
but is better on lines 4-6 than any arm.

## Rates, for calibrating a gate (`results/stats.md`)

Line = 4 bars. Sung span from the sung score MIDI (first note to last note end); 104 notes in every arm.

| arm | bpm | seconds per line | sung span s | notes/s | syllables/s |
|---|---|---|---|---|---|
| B0 | 60 | 16.0 | 144 | 0.72 | 0.69 |
| T76 | 76 | 12.6 | 113.7 | 0.91 | 0.88 |
| T90 / FAST | 90 | 10.7 | 96 | 1.08 | 1.04 |

(Syllables/s counts vowel letters over all 12 lyric lines of the file, 100; it is a proportional rate; the notes/s column is exact. Recall and skipped-line
count follow the rate: 0.72 -> 0.51 / 2, 0.91 -> 0.59 / 2, 1.08 -> 0.69-0.74 / 0-1. Working songs in the project run 1.1-1.4 notes/s, so 90 bpm is at the bottom of that range and
not yet above it; the line-duration threshold for line 1 to lock lies between 12.6 s and 10.7 s, a gate on line duration of about 11 s or less, notes/s of about 1.0 or more, is consistent with these data.)

Swing: the guide at 90 bpm measures 1.71 (n 71), at 76 bpm 1.80 (n 81) (the original 60 bpm guide: 2.0); the covers' mix swing is 1.16 (T90) and 1.10 (T76) median, i.e. ACE
flattens the shuffle, as in the earlier blues covers (cover swing not re-measured for B0/FAST here). Guide harness (own MIDI): T90 recall 0.875 (Whisper 0.768), T76 0.732 (0.804), 0 skipped each.

## Concerns

- T90 median 0.688 misses (a) by 0.06 and the (b) band by 0.012; with n=8 the T90-FAST difference is noise (p 0.70). Line 2 is still dropped in half of the seeds.
- The shuffle is largely gone in the covers (1.1-1.2 vs 1.7 in the guide); the faster tempo does not help that. No listening was done.
- Single draft, single seed set; T76 vs T90 threshold is only bracketed by two points.
- `build.py --transpose 1` mirrors the acceptance build; the 90 bpm draft has no tempo-specific style review (style regression, phrase_check not re-run).

## Files

`progress.md`, `report.md`, `brief.md`, `drafts/` (2 `.lead` + composed `.abc`/`.lyrics.json`), `scripts/` (`build_tempo_guide.sh`, `run_arm.sh`, `run_all_arms.sh`,
`run_remote_spike.py`, `paired.py`, `perline_all.py`, `perline_arms.py`, `stats.py`), `guides/` (JSON + MIDI), `takes/`, `aas/*.json`, `results/` (harness JSON/md, paired, perline, stats, swing, guide scores), `logs/`, `builds/*/{logs,midi,score}`.
Git-ignored: `audio/cover/` (16 covers), guide flac, `aas/*.npz`, builds audio.
