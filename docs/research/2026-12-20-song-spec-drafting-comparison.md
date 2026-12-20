---
status: live
topic: music-generation
---

# Song-spec drafting: author drafts vs YuE2, judged by the scorer

The request was: build a method to gate and score a symbolic song spec, draft specs by hand (Claude), draft them with YuE2, and compare. The scorer design is in `2026-12-20-song-spec-scorer-design.md`; this doc holds the run and its results. The song is verse 1 + chorus of the Umka/Dasha New Year song, in English and Russian (`data/song_spec/lyrics/umka.{en,ru}.txt`).

## Short answer

- **Numbers below are after the code-review fixes** (see *Code review and corrections*); the winners did not change.
- **Both sources produce usable specs.** All 6 author drafts pass the gates. YuE2 passes 4 of 6 at the pre-declared N=3, and 22 of 32 at N=16.
- **Russian lyrics are YuE2's weak point.** 9 of 16 Russian YuE2 drafts fail G1: they have fewer or more notes than the 94 syllables, so no alignment exists. English: 15 of 16 pass.
- **The author drafts score higher on text (0.98 vs 0.88–0.91 mean), harmony (0.95 vs 0.77–0.78) and melody (0.91 vs 0.82–0.83).** YuE2 is a little higher on rhythm (0.84–0.85 vs 0.78).
- **That gap is not evidence that the author drafts are better music.** I wrote both the scorer and the drafts, and I drafted knowing the rules (stresses on beats, chord tones on strong positions). The one metric held out of selection, `key_drift`, does not favour the author drafts: 0.63 mean vs 0.73–0.74 for YuE2. Only listening can settle quality; the previews are rendered (see *Listening*).
- **The two sources write different songs.** Their melodies share only 0.27–0.31 edit similarity, about the same as two YuE2 seeds share with each other (0.33–0.38). Neither pool is a copy of the other.

## What ran

| Step | What | Where |
|---|---|---|
| Scorer | Gates G0–G5, text / melody / rhythm / harmony scores, held-out `key_drift`, lexicographic best-of-N | `scripts/music_spec/score_spec.py` |
| YuE2 drafts | `YuE2GenerateABC`, int8 3B checkpoint, local ComfyUI, seeds 1–3 (pre-declared comparison), then seeds 4–16 as context; ~4 s each | `scripts/music_spec/yue2_draft.py`, `data/song_spec/drafts/yue2/` |
| YuE2 lyric alignment | YuE2 ABC carries no lyrics; a DP aligner places the syllables by a proxy objective (stress on strong, long notes; line ends at rests). Not guaranteed optimal for the scorer: the review found one-note moves that raise the text mean by up to 0.02 | `scripts/music_spec/align.py` |
| Author drafts | Three per language, written as lead sheets (syllable:pitch:duration, chords per bar) and formatted to native YuE2 ABC | `scripts/music_spec/compose.py`, `data/song_spec/drafts/claude/*.lead` |
| Comparison | Pool summaries; YuE2-report D.1 agreement metrics within and between pools | `scripts/music_spec/compare.py`, `exp_output/song_spec/comparison.json` |
| Previews | Plain additive-tone melody + block chords, WAV, not in git | `scripts/music_spec/render_preview.py`, `exp_output/song_spec/preview/` |

The author drafts:

| Draft | Meter | Key | Tempo | Idea |
|---|---|---|---|---|
| en_A / ru_A | 4/4 | Eb | 66 | Two bars per line, stresses on beats; chorus a sixth higher; V7–I cadences |
| en_B | 6/8 | F | dotted quarter 60 | Barcarolle, four bars per line, chorus lifts to C5–F5 |
| ru_B | 3/4 | F | 66 | Waltz-like, arpeggiated |
| en_C | 3/4 | Cm | 84 | Minor verse, chorus in the relative major, back to C minor through G7 |
| ru_C | 4/4 | Cm | 66 | Dotted rhythms and syncopation; same minor/relative-major plan |

## Results

### Pool summary

Means over drafts that pass the gates; YuE2 N=16 includes seeds 1–3.

| Pool | Pass | Mean length | text | melody | rhythm | harmony | key_drift (held out) |
|---|---|---|---|---|---|---|---|
| Author, N=3 per language | 6/6 | 60 s | 0.98 | 0.91 | 0.78 | 0.95 | 0.63 |
| YuE2, N=3 per language | 4/6 | 94 s | 0.91 | 0.82 | 0.85 | 0.77 | 0.80 |
| YuE2, N=16 per language | 22/32 | 93 s | 0.88 | 0.83 | 0.84 | 0.78 | 0.74 |

Winners by the selection rule (gates → non-dominated → 0.05 bands on text, melody, harmony → best rhythm):

| Language | Author | YuE2 N=3 | YuE2 N=16 |
|---|---|---|---|
| EN | en_A | en_s2 | en_s5 |
| RU | ru_A | ru_s2 (the only one passing) | ru_s5 |

### Every draft

`shift` is the transposition G2 applies to fit A3–A5 (YuE2 writes the female vocal at notated pitch around G4–D#6).

| Pool | Draft | Gates | Key | BPM | Bars | Seconds | Shift | text | melody | rhythm | harmony | key_drift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| author | en_A | pass | Eb | 66 | 16 | 58.2 | 0 | 1.00 | 0.90 | 0.88 | 0.94 | 0.70 |
| author | en_B | pass | F | 90 | 29 | 58.0 | 0 | 1.00 | 0.89 | 0.72 | 0.95 | 0.51 |
| author | en_C | pass | Cm | 84 | 29 | 62.1 | 0 | 0.99 | 0.90 | 0.74 | 0.94 | 0.61 |
| author | ru_A | pass | Eb | 66 | 16 | 58.2 | 0 | 1.00 | 0.92 | 0.72 | 0.96 | 0.70 |
| author | ru_B | pass | F | 66 | 24 | 65.5 | 0 | 1.00 | 0.90 | 0.71 | 0.96 | 0.40 |
| author | ru_C | pass | Cm | 66 | 16 | 58.2 | 0 | 0.92 | 0.93 | 0.89 | 0.93 | 0.82 |
| yue2 | en_s1 | pass | Bb | 67 | 26 | 93.6 | -1 | 0.84 | 0.89 | 0.83 | 0.77 | 0.57 |
| yue2 | en_s2 | pass | Bb | 67 | 25 | 89.1 | -3 | 0.92 | 0.88 | 0.86 | 0.75 | 0.90 |
| yue2 | en_s3 | pass | Bb | 66 | 28 | 99.5 | -3 | 0.96 | 0.70 | 0.85 | 0.81 | 0.86 |
| yue2 | en_s4 | pass | Bb | 65 | 23 | 84.9 | -1 | 0.88 | 0.87 | 0.87 | 0.66 | 0.92 |
| yue2 | en_s5 | pass | Bb | 65 | 25 | 92.3 | -1 | 0.96 | 0.89 | 0.85 | 0.84 | 0.21 |
| yue2 | en_s6 | pass | Bb | 66 | 27 | 72.3 | -3 | 0.82 | 0.76 | 0.83 | 0.87 | 0.69 |
| yue2 | en_s7 | pass | Dm | 76 | 40 | 94.7 | -5 | 0.98 | 0.81 | 0.86 | 0.85 | 1.00 |
| yue2 | en_s8 | pass | Bb | 68 | 30 | 103.7 | -5 | 0.92 | 0.84 | 0.86 | 0.86 | 0.66 |
| yue2 | en_s9 | pass | Bb | 66 | 24 | 87.3 | -1 | 0.91 | 0.85 | 0.86 | 0.65 | 0.50 |
| yue2 | en_s10 | FAIL G5 | Bb | 72 | 34 | 83.8 | -3 | – | 0.89 | 0.89 | 0.77 | 0.59 |
| yue2 | en_s11 | pass | Bb | 68 | 36 | 124.9 | -3 | 0.98 | 0.68 | 0.85 | 0.72 | 0.73 |
| yue2 | en_s12 | pass | Dm | 69 | 22 | 75.2 | -5 | 0.92 | 0.93 | 0.82 | 0.56 | 1.00 |
| yue2 | en_s13 | pass | C | 66 | 33 | 120.0 | -5 | 0.57 | 0.76 | 0.85 | 0.86 | 0.89 |
| yue2 | en_s14 | pass | Bb | 66 | 32 | 116.4 | -5 | 0.94 | 0.79 | 0.88 | 0.78 | 0.81 |
| yue2 | en_s15 | pass | Bb | 68 | 26 | 92.2 | -5 | 0.98 | 0.79 | 0.86 | 0.81 | 0.50 |
| yue2 | en_s16 | pass | Bb | 66 | 27 | 94.1 | -5 | 0.94 | 0.87 | 0.86 | 0.70 | 0.86 |
| yue2 | ru_s1 | FAIL G1 | Gm | 69 | 23 | 80.0 | -5 | – | 0.57 | 0.87 | 0.64 | 0.58 |
| yue2 | ru_s2 | pass | D#m | 67 | 27 | 94.0 | -2 | 0.92 | 0.82 | 0.87 | 0.77 | 0.86 |
| yue2 | ru_s3 | FAIL G1 | Gm | 66 | 29 | 105.9 | -6 | – | 0.56 | 0.91 | 0.61 | 1.00 |
| yue2 | ru_s4 | pass | Gm | 65 | 23 | 84.9 | -5 | 0.54 | 0.86 | 0.85 | 0.86 | 0.62 |
| yue2 | ru_s5 | pass | Am | 65 | 25 | 92.3 | -3 | 0.91 | 0.88 | 0.77 | 0.96 | 0.71 |
| yue2 | ru_s6 | pass | Bbm | 66 | 22 | 80.0 | -4 | 0.72 | 0.81 | 0.80 | 0.69 | 0.72 |
| yue2 | ru_s7 | FAIL G1 | Dm | 90 | 47 | 94.0 | -1 | – | 0.63 | 0.69 | 0.74 | 0.67 |
| yue2 | ru_s8 | FAIL G1 | Bbm | 68 | 25 | 88.7 | -4 | – | 0.65 | 0.88 | 0.60 | 0.71 |
| yue2 | ru_s9 | FAIL G1, G5 | Gm | 64 | 49 | 91.9 | -1 | – | 0.67 | 0.88 | 0.69 | 0.58 |
| yue2 | ru_s10 | FAIL G1 | Dm | 69 | 23 | 80.0 | -5 | – | 0.68 | 0.82 | 0.67 | 0.88 |
| yue2 | ru_s11 | FAIL G1 | Bbm | 64 | 27 | 101.7 | -4 | – | 0.60 | 0.88 | 0.69 | 1.00 |
| yue2 | ru_s12 | pass | Dm | 69 | 26 | 90.9 | -5 | 0.92 | 0.90 | 0.76 | 0.78 | 0.86 |
| yue2 | ru_s13 | FAIL G1, G5 | Cm | 66 | 30 | 108.2 | -3 | – | 0.66 | 0.89 | 0.68 | 0.75 |
| yue2 | ru_s14 | pass | Gm | 70 | 25 | 86.1 | -3 | 0.94 | 0.86 | 0.85 | 0.74 | 0.86 |
| yue2 | ru_s15 | pass | Bb | 68 | 24 | 81.2 | -5 | 0.90 | 0.75 | 0.83 | 0.78 | 0.50 |
| yue2 | ru_s16 | FAIL G1, G5 | Dm | 64 | 24 | 87.7 | -8 | – | 0.60 | 0.87 | 0.66 | 0.83 |

A failing draft's melody score includes text-dependent parts computed without lyrics, so it is not comparable with passing drafts.

### Similarity (YuE2 report D.1 metrics)

Melody: edit similarity of interval sequences (transposition-free). Chords: edit similarity of root+triad labels taken relative to each draft's tonic, so drafts in different keys compare by function. Rhythm: F1 over consecutive inter-onset intervals matched in order, tolerance min(0.125, 0.25·d) beats, as in D.1; across different meters it is only a rough figure.

| Pair | melody | chords | rhythm F1 |
|---|---|---|---|
| Author EN, mean over pairs | 0.31 | 0.27 | 0.52 |
| Author RU, mean over pairs | 0.41 | 0.31 | 0.69 |
| YuE2 EN N=16, mean over pairs | 0.33 | 0.36 | 0.57 |
| YuE2 RU N=16, mean over pairs | 0.35 | 0.35 | 0.62 |
| en_A vs en_s2 | 0.27 | 0.48 | 0.59 |
| en_A vs en_s5 | 0.27 | 0.42 | 0.59 |
| ru_A vs ru_s2 | 0.27 | 0.08 | 0.58 |
| ru_A vs ru_s5 | 0.31 | 0.09 | 0.59 |

ru_A vs YuE2 RU chords near 0 is expected: ru_A is in Eb major, the YuE2 RU winners are minor-key (D#m, Am), so even relative labels differ.

## What the drafts look like

- **YuE2** writes 23–49 bars, including instrumental intro and outro bars where the vocal rests, so its drafts run ~90 s for the same 8 lyric lines my drafts cover in ~60 s. It puts the female vocal at notated pitch (G4–D#6 range), which is why G2 needs the transposition. It uses many repeated-pitch runs (`d4d2d2d4d2d6`), the "monotonous" pattern the YuE2 report itself flags in appendix E. Its harmony scores are pulled down by sung non-chord tones on strong beats (`chord_tone_fit`); before the review fix, chords over its instrumental bars also counted against it. It defaults strongly to Bb major (13 of 16 EN seeds).
- **The author drafts** are built line by line against the lyric stresses: every stressed syllable sits on a beat, every unstressed one off it, chord tones fall on strong positions, and each section ends with a dominant–tonic cadence. They are shorter, with no instrumental bars. Their weakness by the scorer is rhythm: long held line endings repeat, and 6/8 and 3/4 drafts with steady eighth motion score lower on monotony and syncopation.

## Fairness caveats

These limit what the comparison shows. They are stated in the scorer design and repeated here because they matter for reading the numbers.

- **I wrote the scorer and the author drafts.** The rules I drafted against are the rules the scorer checks. High text and harmony scores for the author pool partly measure that.
- **The validator was in my loop, not in YuE2's.** I fixed gate failures (at most 3 rounds per draft, see below); YuE2 drafts were scored as generated. YuE2 got an automatic lyric alignment from the DP aligner instead. It is good but not scorer-optimal (review F6), so YuE2's text scores may be understated by about 0.01–0.02.
- **The scorer was revised after seeing YuE2 drafts.** G2 changed from a strict A3–A5 range to "one global transposition, span ≤ 24 semitones" (commit d3e7971), because YuE2 notates the female vocal 1–8 semitones above our band; the strict gate failed every YuE2 draft for a notation convention. G1 was relaxed to compare whole words and syllable counts instead of exact syllable boundaries (commit ab26004), found by the first author draft (сер-дце vs серд-це); the relaxation is what the design doc already said, and it cannot have hurt YuE2 because the aligner writes the lyric file's own syllables. Both revisions were committed before the author drafts were scored.
- **N is equal (3 per language) only in the pre-declared comparison.** The N=16 YuE2 run is context: it shows what cheap best-of-N buys, which is the YuE2 report's own recommendation.
- **The held-out metric is weak.** `key_drift` measures how well 4-bar windows agree with the declared key. Modulating on purpose (en_C, ru_C and ru_B's chorus go to the relative major) lowers it, so it is a descriptor, not a quality score.

### Author revision log

| Draft | Rounds | What failed |
|---|---|---|
| ru_A | 1 | Passed after the G1 boundary fix above (no change to the draft) |
| ru_B | 1 | – |
| ru_C | 2 | Round 1: a chorus line one sixteenth too long pushed a tie across a pitch change (G0), exposing a tie bug in `compose.py`, fixed; the line shortened |
| en_A | 1 | – |
| en_B | 2 | Round 1: the pickup was written as its own lyric line (G1 line count) |
| en_C | 1 | – |

No draft was edited to raise a soft score.

## Code review and corrections

A subagent reviewed `scripts/music_spec/` after the first version of this doc (report and 17 reproduction scripts in `exp_output/song_spec/review/`). Fixed, with regression tests:

- **High: every downbeat after bar 1 had metric weight 0.5** (`Spec.bar_at` gave an exact barline to the previous bar). `downbeat_function` was 1.0 for every draft and `stress_fit` was wrong for 4 of 6 author drafts and 8 YuE2 drafts. The YuE2 drafts were re-aligned and everything re-scored.
- **G1 now checks each syllable's line**, not only the line count. Only the author writes their own sidecar, so moving a line break to raise `line_ends` was open to the author pool alone. No existing draft did it.
- **`harmonic_rhythm` counted chords over YuE2's instrumental intro/outro bars** and was too harsh on two YuE2 drafts.
- **`cadence` scored intro pickups and empty sections as section ends.** Only sections that end a lyric line count now.
- Smaller: a key change now fails G0 (the scorer assumes one key); G4 checks the chord under every sung note; G5 checks leaps across a line break when there is no breath; `m(maj7)` counts as minor; `compose.py` reads `#` in `F#4` and `key: F#m` as a sharp and refuses triplet durations and uneven chord splits; `compare.py` uses the D.1 inter-onset-interval F1.

Kept as they are, now written into the design doc: `stress_fit` breaks metric-weight ties by duration (an agogic accent), `leap_recovery` counts leaps above a fourth, and `development` scores each phrase by its best-related phrase.

Not changed: the aligner's proxy objective (F6, worded above). The corruption calibration asserts drops on Silent Night only. Run over every passing draft, 18 corruptions did not lower their target, all on low-scoring YuE2 drafts with no room to drop (`repro/r14_calibration_on_drafts.py`).

## Listening

The previews are plain tones, rendered by `render_preview.py` for hearing notes, not sound:

```
exp_output/song_spec/preview/claude_en_A.wav   claude_ru_A.wav
exp_output/song_spec/preview/yue2_en_s2.wav    yue2_en_s5.wav    (transposed -3)
exp_output/song_spec/preview/yue2_ru_s2.wav    (-2)   yue2_ru_s5.wav  (-3)
```

A better listen for the YuE2-native path: either winner's ABC can go to `YuE2GenerateMusic` as a fixed prefix, which renders it as sung audio. That is not done yet.

## What this means for the pipeline

- The scorer is fit for its first job, **rejecting** drafts: G1 catches every syllable-count mismatch, which is the failure that would break a vocal synth downstream.
- For **choosing** among passing drafts, the scorer prefers what it was told to prefer; its preferences still need a listening check before they are trusted. The listening test can be blind: the previews are files without the pool in the content.
- For Russian, YuE2 alone is unreliable at N=3 (1 of 3 pass). Best-of-16 fixes that at the cost of ~1 minute. The author path does not have the problem because the lead-sheet format makes the syllable count explicit.

## Reproduce

```bash
# YuE2 drafts (local ComfyUI with the YuE2 nodes on port 8190)
uv run --no-project python -m scripts.music_spec.yue2_draft --lang en --seeds 1 2 3
uv run --no-project --with pronouncing python -m scripts.music_spec.align data/song_spec/drafts/yue2/en_s1.abc data/song_spec/lyrics/umka.en.txt
# author drafts
python3 -m scripts.music_spec.compose data/song_spec/drafts/claude/en_A.lead
# score, compare, render
uv run --no-project --with pronouncing python -m scripts.music_spec.score_spec data/song_spec/drafts/claude/en_*.abc --out exp_output/song_spec/claude_en.json
uv run --no-project --with pronouncing python -m scripts.music_spec.compare --pool claude=exp_output/song_spec/claude_en.json,exp_output/song_spec/claude_ru.json --pool yue2_n16=exp_output/song_spec/yue2_en_n16.json,exp_output/song_spec/yue2_ru_n16.json --drafts claude=data/song_spec/drafts/claude --drafts yue2_n16=data/song_spec/drafts/yue2 --out exp_output/song_spec/comparison.json
uv run --no-project --with numpy python -m scripts.music_spec.render_preview data/song_spec/drafts/claude/en_A.abc --out exp_output/song_spec/preview
```

Tests: `uv run --no-project --with pytest --with pronouncing --with numpy python -I -m pytest tests/music_spec -q`.
