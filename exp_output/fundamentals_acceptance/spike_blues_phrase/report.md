# Blues with a 2-bar vocal phrase and a 2-bar fill (spike_blues_phrase, 2026-12-23)

Answer: **(d). The words pass in all three arms, but the fills come out empty.** Recall median P60 0.812, P76 0.866, P90 0.857, each with median 0
skipped lines, against 0.696 for T90L (the same-box reference, 0.5 skipped). On words alone this would be (a) with 60 bpm as the slowest passing
tempo. It is (d) because ACE copies the guide's silence: in the fill windows the cover is 39-41 dB under its sung level (vocal and mix alike), no
GigaAM words, and the harness fails every phrase take on `dead_air` (0 of 8 T90L takes fail it). "Fills sung over" (the brief's wording of (d))
did not happen; the fills are not filled at all.

## Arms

`drafts/blues_p{60,76,90}.lead`: `blues_ru_a1` with only the durations rewritten (syllables in the first 18-21 eighths of each 32, the rest rest);
same words, chords, pitches and all 104 notes (`scripts/check_same.py`). Brief asked for about 16-18: lines are 18-21, because stresses on beats
and nothing unstressed on a downbeat do not fit tighter. Built with `scripts/build_phrase_guide.sh` (Awata pexp60fixvib, +1, `--acc none`).
Covers: local RTX 5090, ComfyUI 8244, K=3 (the recipe's default is K=2; K=3 is the brief's and the earlier blues spikes'), cs 1.0, acute,
blues_shuffle, `umka_blues.ru.txt`, 8 production seeds; T90L = the stored T90 guide of spike_blues_tempo re-covered here. Harness v1.4, each arm
against its own score MIDI. Guide harness recall (GigaAM / Whisper): P60 0.750 / 0.929, P76 0.804 / 0.875, P90 0.768 / 0.875, 0 skipped.

## Arms

| arm | recall per seed | recall median | Whisper median | skipped median | kappa median | aas coverage median | mix swing median |
|---|---|---|---|---|---|---|---|
| t90l | 0.70 0.71 0.70 0.70 0.59 0.70 0.59 0.80 | 0.696 | 0.625 | 0.5 | 0.56 | 0.946 | 1.13 |
| p60 | 0.86 0.82 0.73 0.82 0.80 0.79 0.77 0.86 | 0.812 | 0.857 | 0.0 | 0.54 | 0.945 | 1.70 |
| p76 | 0.88 0.89 0.86 0.80 0.91 0.82 0.88 0.70 | 0.866 | 0.857 | 0.0 | 0.51 | 0.938 | 1.45 |
| p90 | 0.89 0.88 0.86 0.86 0.91 0.86 0.86 0.82 | 0.857 | 0.911 | 0.0 | 0.54 | 0.946 | 1.56 |

## Paired against t90l (arm - t90l, per seed; three tests, raw p)

| arm | diffs s1..s8 | median | mean | better / worse | sign-flip p |
|---|---|---|---|---|---|
| p60 | +0.16 +0.11 +0.04 +0.12 +0.22 +0.09 +0.18 +0.05 | +0.116 | +0.121 | 8 / 0 | 0.008 |
| p76 | +0.18 +0.18 +0.16 +0.11 +0.32 +0.12 +0.29 -0.11 | +0.170 | +0.157 | 7 / 1 | 0.023 |
| p90 | +0.20 +0.16 +0.16 +0.16 +0.32 +0.16 +0.27 +0.02 | +0.161 | +0.181 | 8 / 0 | 0.008 |

T90L local median 0.696 vs stored shard T90 0.688.

## Line timing (score.json of each build; seconds first to last sung note per line, notes per second within it)

| arm | bpm | slot s | sung span s per line 1..9 | median span | notes per line | notes/s per line 1..9 | median notes/s |
|---|---|---|---|---|---|---|---|
| t90l | 90 | 10.7 | 10.4 10.4 10.7 10.2 10.2 10.2 10.2 10.2 10.2 | 10.2 | 104 | 1.05 1.05 1.13 1.17 1.17 1.17 1.08 1.08 1.17 | 1.13 |
| p60 | 60 | 16.0 | 9.7 9.7 9.7 8.3 8.3 9.0 8.3 8.3 10.0 | 9.0 | 104 | 1.14 1.14 1.24 1.44 1.44 1.33 1.32 1.32 1.20 | 1.32 |
| p76 | 76 | 12.6 | 7.6 7.6 7.6 6.6 6.6 7.1 6.6 6.6 7.9 | 7.1 | 104 | 1.44 1.44 1.57 1.82 1.82 1.69 1.67 1.67 1.52 | 1.67 |
| p90 | 90 | 10.7 | 6.4 6.4 6.4 5.6 5.6 6.0 5.6 5.6 6.7 | 6.0 | 104 | 1.71 1.71 1.86 2.16 2.16 2.00 1.98 1.98 1.80 | 1.98 |

## Per line: GigaAM coverage (median over seeds) / skipped seeds / ACE path frames (median)

| line | t90l | p60 | p76 | p90 |
|---|---|---|---|---|
| 1 | 0.79 / 1 / 54 | 1.00 / 0 / 2 | 0.93 / 0 / 58 | 1.00 / 0 / 58 |
| 2 | 0.50 / 3 / 110 | 1.00 / 0 / 100 | 1.00 / 0 / 84 | 1.00 / 0 / 75 |
| 3 | 1.00 / 0 / 128 | 1.00 / 0 / 120 | 1.00 / 0 / 94 | 1.00 / 0 / 82 |
| 4 | 0.79 / 0 / 80 | 0.86 / 0 / 75 | 0.86 / 0 / 63 | 0.86 / 0 / 59 |
| 5 | 0.71 / 0 / 82 | 0.64 / 1 / 84 | 0.86 / 0 / 68 | 0.86 / 0 / 62 |
| 6 | 0.83 / 1 / 130 | 1.00 / 0 / 114 | 1.00 / 0 / 90 | 1.00 / 0 / 77 |
| 7 | 1.00 / 0 / 110 | 1.00 / 0 / 90 | 1.00 / 0 / 76 | 1.00 / 0 / 69 |
| 8 | 1.00 / 0 / 116 | 0.90 / 1 / 96 | 1.00 / 0 / 88 | 1.00 / 0 / 72 |
| 9 | 0.92 / 0 / 120 | 1.00 / 0 / 116 | 1.00 / 0 / 97 | 1.00 / 0 / 84 |
| all, median frames | 112 | 94 | 81 | 72 |

## Dropouts (diagnosis_recall/dropouts.py: >= 150 ms, 30 dB under the take median, first and last 2 s ignored)

| files | takes with a dropout | total silent s (8 takes) | median silent s per take | guide dropouts | guide silent s |
|---|---|---|---|---|---|
| t90l | 8 / 8 | 30.7 | 3.8 | 26 | 7.7 |
| p60 | 0 / 8 | 0.0 | 0.0 | 8 | 52.1 |
| p76 | 0 / 8 | 0.0 | 0.0 | 8 | 41.1 |
| p90 | 0 / 8 | 0.0 | 0.0 | 8 | 34.5 |

## Fill check

Sung window: first to last sung note of a line. Fill window: last note + 0.3 s to the next line's first note - 0.2 s. T90L has no fills
(its gaps are shorter than the margins), so its row is empty.

| arm | fill s | guide mix fill-sung dB | vocal fill-sung dB (median of 8) | mix fill-sung dB (median) | vocal active share of fill (median) | fill windows with audible words GigaAM / Whisper (of 72) | GigaAM / Whisper words in fills, total |
|---|---|---|---|---|---|---|---|
| p60 | 58.8 | -35 | -40.0 | -39.2 | 0.00 | 0 / 2 | 0 / 4 |
| p76 | 45.5 | -35 | -44.5 | -41.4 | 0.00 | 0 / 0 | 0 / 0 |
| p90 | 37.7 | -35 | -40.9 | -39.6 | 0.00 | 0 / 0 | 0 / 0 |
| t90l | -0.9 | nan | nan | nan | nan | 0 / 0 | 0 / 0 |

The only words read in any fill are Whisper's "продолжение следует" twice (p60_s2, L4 and L5), its usual invention on near-silence; GigaAM reads
nothing.

## Dropouts

`diagnosis_recall/dropouts.py` reports **no** dropout in any phrase take (table above). That is a blind spot, not a result: its reference is the
take's median level, and in these takes most 50 ms frames are not voice, so the median sits about 30 dB under the sung level and the threshold
about 60 dB under it (`results/levels.md`; fills are at -45 dB). The same rule with the reference taken from the sung windows
(`scripts/dropouts_sungref.py`):

| arm | takes with a silent stretch | total silent s (8 takes) | median silent s per take | stretches per take (median) | guide silent s |
|---|---|---|---|---|---|
| t90l | 8 / 8 | 33.3 | 4.1 | 16.0 | 7.9 |
| p60 | 8 / 8 | 486.4 | 60.9 | 11.0 | 56.3 |
| p76 | 8 / 8 | 378.6 | 47.4 | 11.0 | 44.1 |
| p90 | 8 / 8 | 316.5 | 39.2 | 10.0 | 37.6 |

Silent seconds include what precedes the first line and follows the last (only 2 s are ignored at each end).

## The band disappears as well

| arm | instrumental minus vocal dB, s1..s8 | median |
|---|---|---|
| t90l | -6 -5 -6 -8 -4 -4 -6 -6 | -5.7 |
| p60 | -13 -35 -7 -8 -16 -28 -6 -5 | -10.7 |
| p76 | -26 -23 -23 -20 -21 -20 -26 -23 | -22.6 |
| p90 | -26 -40 -12 -21 -12 -13 -27 -41 | -23.6 |

The phrase covers carry much less accompaniment than T90L, several takes almost none, and none has any in the fills. So the recall gain is
**confounded**: ACE's own band costs words (see the recipe's *Guide accompaniment* row), and these takes have less of it. It does not explain all
of the gain in P60: its four takes with a band near T90L's level (s3, s4, s7, s8: -7, -8, -6, -5 dB) score 0.73, 0.82, 0.77, 0.86, median 0.795.
That is a post-hoc subset of 4, not a test.

## Validator refusals: the composer cannot write this phrasing yet

The original artifacts pass all five stage validators and reassemble to the original lead. With the new rhythm, plan, harmony and skeleton pass;
`rhythm` and `surface` refuse all 9 lines at all three tempos (`results/validators.txt`):

- `line N: the skeleton cannot be sung on this rhythm: each chord needs its own note at its onset or within a beat of it, and the last note carries
  the last skeleton note; no note near Eb7 at eighth 24, Bb7 at eighth 28` (line 9: `Bb7 at eighth 24, Eb7 at eighth 28`)
- `line N: the last chord's skeleton note is not sung at or within a beat of it`

The cause is structural: the skeleton wants a sung note for every chord, and bar 4 of each line is now fill. It cannot be met within the brief's
rules. The build does not call these validators, so `compose.build`, the symbolic build and the guide went through without change to `scripts/`.
A first try also had `line 9: 5 notes of the same length in a row ... (at most 4)` and phrase_check's short last note on line 9; both fixed in the
rhythm (`results/*_first_try.*`). Final: `phrase_check` 0/9 lines flagged (corpus notes: 67 % of lines end on a beat, 33 % on a stable note, the
latter as in the original); `score_spec` passes (text 0.93, melody 0.88, rhythm 0.75, harmony 0.97; original 0.96 / 0.88 / 0.87 / 0.92).

## Concerns

- No listening was done. The covers are close to a cappella with long silences; as songs they are not usable as they are.
- Density and phrasing are not separated: phrase arms sing at 1.32 / 1.67 / 1.98 notes/s against T90L's 1.13, and have rests and less band.
- ACE path frames are not a reliable gate here: line 1 of P60 has 2 frames (median) and coverage 1.00.
- Mix swing of the phrase arms (1.45-1.70, T90L 1.13) is read mostly off the voice, so it does not show that ACE's band would swing.
- Three arms against one reference are three tests; p values are raw (0.008, 0.023, 0.008).
- The dropout tool should take its reference from voiced frames before it is used as a gate.

## Files

`progress.md`, `brief.md`, `drafts/`, `guides/`, `builds/*/{logs,midi,score}`, `takes/`, `aas/*.json`, `results/`, `logs/`,
`scripts/` (`make_drafts.py`, `check_same.py`, `build_phrase_guide.sh`, `run_arm.sh`, `run_all_arms.sh`, `separate.py`, `score_all.sh`,
`measures.py`, `fills.py`, `levels.py`, `dropouts_sungref.py`, `inst_level.py`). Git-ignored: `audio/cover/` (32 covers), `vocals/`, guide and
build audio, `aas/*.npz`.
