---
status: live
topic: music-generation
---

# Song-spec scorer: gates, scores and selection, with ideas taken from the YuE2 report

## Purpose

Kirill's direction (2026-12-20):

1. Build a method that gates and scores a song spec (melody, chords and lyrics on notes).
2. I draft specs myself.
3. YuE2 drafts specs.
4. Compare the two.

This doc is the scorer's design. The comparison results go in a separate dated doc once they exist.

The scorer implements the "checks against the spec" in `2026-12-20-music-studio-pipeline-design-v2.md`. That design
ranks the theory checks; this doc makes them concrete and adds what the YuE2 report suggests.

## What the YuE2 report offers a scorer

Source: the YuE2 technical report. It is archived as text at
`sources/2026-12-20-conditioned-vocal/repos/YuE2-technical-report.txt`; section and line numbers below refer to that
file. The repo's evaluation guide is `repos/YuE/skills/yue2-music/references/listening-and-evaluation.md`.

**YuE2 never scores the symbolic score's musical quality directly.**
- Quality is judged on audio: SongBench, SongEval, AudioBox PQ, Qwen3-Omni prompt adherence, and phoneme error rate
  from ASR.
- Symbolic metrics appear only to measure whether the audio realizes the score.
- So there is no ready-made symbolic quality scorer to copy. The ideas below are borrowed from other uses.

**Score-to-render agreement metrics (Appendix D.1, l. 2546–2680).** These are exactly defined and cheap:
- **Melody similarity:** 1 − edit distance / max length, over sounding pitches in semitones. Tied notes are merged;
  octaves are distinct; timing is ignored.
- **Chord similarity:** the same formula over root plus triad quality (maj, min, dim, aug, sus). Extensions and
  inversions are dropped and consecutive duplicates merged.
- **Rhythm F1:** over consecutive vocal onset intervals in beats. An interval d matches an estimate e when
  |e − d| ≤ min(0.125, 0.25·d) beats, with order-preserving one-to-one matching.
- **Key agreement:** the MARBLE weights. 1 for the same key, 0.5 for a tonic a fifth above in the same mode, 0.3 for
  the relative key, 0.2 for the parallel key, otherwise 0.
- **Tempo:** |log(estimate / target)|, and accuracy within 8 %.
- **Section-boundary F1:** within 2 beats, after one global shift.

**How we use these metrics:**
- **Post-render check.** Does the DiffSinger guide vocal, and later the RVC output, still sing the spec? Transcribe
  the vocal f0 to notes, then compare. This replaces the vague "±80 ms onset agreement" in the v2 design with a
  defined F1.
- **Draft-to-draft distance.** It measures diversity among best-of-N drafts, and how the chorus recalls the verse.

**Every metric must beat a mismatched control (5.1, Table 3).**
- YuE2 scored each audio against its own score, against the other score for the same prompt, and against audio made
  without a score. The results were 0.95 / 0.22 / 0.21 on melody.
- A metric that cannot separate "own" from "mismatched" measures nothing. Our earlier click detector failed exactly
  this test: it fired on onsets after silence.
- **So our calibration is built the same way.** Every score is computed on the real draft and on controlled
  corruptions: lyrics shifted by one syllable, pitches perturbed within the scale, chords shuffled, durations
  flattened, a phrase repeated literally. A test fails if the targeted score does not drop.

**Lexicographic best-of-N with tolerance bands (A.3, l. 1943–1956).**
- **YuE2's procedure:** drop candidates dominated on all criteria; keep those within 0.10 of the best Musicality,
  then within 0.10 of the best remaining Q3O; pick the lowest PER.
- **Why it beats a weighted sum:** a primary criterion cannot be bought back by a secondary one, and the band stops
  noise in the primary from deciding alone.
- **We adopt the same structure:** hard gates, then text setting, then melody, then harmony, then rhythm.

**A metric left out of selection, as independent evidence (4.1, l. 610).** YuE2 reports AudioBox PQ but does not
select on it, so PQ can confirm that selection did not just game the selecting metrics. The report also flags
HeartMuLa: it trained on SongEval and AudioBox, then scored well on them (l. 614, 655). We therefore keep one scorer
output out of the selection rule: the tonal-stability (key drift) curve.

**What musicians listened for, made computable (4.2, Fig. 9; Appendix E; D.4.3).** The expert criteria are:
- **Melody:** phrase shape, development, memorability.
- **Chord progression:** harmonic coherence, movement, fit with the melody.

The worked example contrasts a planned song with an unplanned one. Each observation suggests a feature:

| Observation in the report | Computable feature |
|---|---|
| The planned verse varies a low–low–high–high motif; the unplanned verse repeats B–D–E–E literally four times | **Motif development:** phrase pairs with high contour similarity but pitch sequences that are not identical score up. Literal repetition scores down |
| The chorus recalls the verse motif an octave higher, with longer phrase endings | **Chorus recall:** the best contour match between chorus and verse phrases. Also the register lift (chorus mean pitch minus verse mean) and longer chorus phrase-end notes |
| A gray chord transition breaks the bass descent | **Bass motion:** the share of chord-root moves that are a step or a fifth, and broken stepwise descents |
| A continuous sixteenth-note texture sounds monotonous; syncopation and varied lengths animate | **Rhythmic variety:** duration entropy, the longest run of equal durations, and the syncopation share |
| The closing line is reprised and the ending settles | **Cadence:** each section ends on the tonic, or on V→I; final-note stability |

**Other practical lessons:**
- **ABC is sampled without grammar constraints.** 4 of 384 generated scores were truncated or invalid (D.1). Parse
  validity is gate zero.
- **Run ASR several times and keep the minimum PER.** YuE2 takes the best of four transcriptions, because ASR is
  noisy. Our later lyric-coverage check on audio should do the same.
- **YuE2 accepts an edited ABC as a fixed prefix** and renders it (2.5). Any spec written in YuE2's native ABC dialect
  can be rendered by the same model. A later audio comparison can therefore put both drafters' scores through one
  renderer.
- **Keep the evidence types separate** (the repo's evaluation guide):
  - symbolic checks prove structure, not pleasantness;
  - PER proves recognisability, not syllable-to-note timing;
  - listening is its own claim;
  - small self-run comparisons are sanity checks, not benchmarks.
- **Report failed attempts.** Never pick a favourable seed after seeing the scores.

## Common format

Both drafters write YuE2's native ABC dialect: `V: Vocal` and `V: Ins` voices, quoted chord symbols in the vocal part,
and `% verse` / `% chorus` section comments. The lyrics go in a sidecar, because the dialect forbids `w:` lines.

**Parser.** YuE's own `abc_tools.parse_abc` (Apache-2.0), vendored. It has the dialect's accidental semantics
(propagated by letter across octaves) and rejects unsupported syntax. Using one parser for both drafters keeps the
comparison fair. Either draft can later be rendered by `YuE2GenerateMusic`.

**Lyric sidecar** (`<draft>.lyrics.json`):
- **Fields:** language, the lyric lines, and one token per vocal note: a syllable, or `_` for a melisma
  continuation. Each line maps to a contiguous run of notes.
- **Author's drafts:** I write the sidecar.
- **YuE2's drafts:** a dynamic-programming aligner writes it (see *Fairness*).

**Stress source:**
- **Russian:** ruaccent, then checked by hand. ё is always stressed.
- **English:** CMUdict primary stress. Function words are treated as unstressed. Words missing from CMUdict (names)
  get hand entries.
- Both are stored in `lyrics/<song>.<lang>.json`.

## Gates (hard; any failure removes a draft)

| Gate | Rule |
|---|---|
| G0 parse | The native parser accepts the file. It must have `V: Vocal`, a tempo, a metre, a key, and no truncation. No key change (added after review: scale and tonic are global) |
| G1 lyric coverage | Sidecar syllables, joined per word, equal the lyric text. Each word's syllable count matches the dictionary. Every vocal note carries a syllable or `_`. Each syllable sits on its own lyric line (added after review: line breaks drive `line_ends`, phrases and G5) |
| G2 range | All vocal notes fit the voice range (default A3–A5, MIDI 57–81, a female lyric voice) after one global transposition; fails only if the span exceeds 24 semitones. Revised after the first YuE2 drafts, which notate the female vocal above the band (commit d3e7971); the shift is reported as `transpose_to_range` |
| G3 key | At least 80 % of vocal-note duration is in the declared key's scale. Chromatic notes are allowed below that |
| G4 chords | Every sung note has an active chord symbol |
| G5 singability | No syllable is shorter than 150 ms at the score tempo. No leap exceeds 12 semitones, except across a lyric-line break with a rest of at least a sixteenth. No stretch longer than 10 s goes without a rest or a lyric-line end |

## Scores (soft; 0–1, grouped by the experts' criteria)

**Text setting:**
- `stress_fit`: in each polysyllabic word, the stressed syllable has the highest metric weight among its syllables.
  Equal weights are broken by the syllables' durations (an agogic accent); a full tie counts half. (Recorded after review; this is what the code always did.)
- `downbeat_function`: the share of downbeats *not* given to unstressed syllables of polysyllabic words.
- `line_ends`: the share of lyric-line ends that fall before a rest or on a note of at least one beat.

**Melody:**
- `conjunct`: the share of steps of at most 2 semitones, scored against a vocal band of 0.55–0.85.
- `leap_recovery`: after a leap above 5 semitones (larger than a fourth; raised from 4 during calibration on Silent Night), the share where the next move goes the other way.
- `development`: for each phrase, its best contour similarity to another phrase times (1 − literal identity), averaged over phrases. (The code always did this; the earlier "mean over pairs" wording was wrong.)
- `literal_repeat`: one minus the share of phrases that exactly repeat an earlier phrase's pitches and rhythm.
- `chorus_recall`: the best contour similarity between a chorus and a verse phrase, plus credit for a register lift
  of 2–12 semitones.

**Rhythm:**
- `duration_entropy`, scaled.
- `monotony`: one minus the longest run of equal durations divided by the phrase length.
- `syncopation`: the share of note onsets off the beat that are held across the next beat, scored against a band.

**Harmony:**
- `chord_tone_fit`: the share of vocal-note duration on strong positions (metric weight ≥ 0.5) that is a chord tone.
- `harmonic_rhythm`: chord changes per bar, scored against a 0.5–2 band.
- `bass_motion`: the share of root moves that are a step, a fourth or a fifth.
- `cadence`: the share of section ends whose final chord is the tonic, with a bonus for an approach from V or IV.

**Held out of selection:** `key_drift`, the per-bar key estimate (Krumhansl) agreeing with the declared key.

**Selection:**
1. Remove drafts that fail a gate.
2. Remove drafts dominated on all four group means.
3. Keep drafts within 0.05 of the best text-setting mean.
4. Of those, keep drafts within 0.05 of the best melody mean.
5. Of those, keep drafts within 0.05 of the best harmony mean.
6. Pick the highest rhythm mean.

The bands are 0.05 rather than YuE2's 0.10 because our scores sit on a 0–1 scale. All candidates and all scores are
reported, not only the winner.

## Fairness between the two drafters

- **Same lyrics and format.** Both get the same lyrics: verse 1 and the chorus, in EN and in RU. Both use the same
  style text where applicable, the same parser and the same scorer.
- **Same number of candidates.** Three per language for each drafter, and every candidate is reported.
- **YuE2 gets an automatic lyric alignment.** YuE2 writes no syllables, so its melody is aligned to the lyrics by
  dynamic programming over a proxy of the text-setting score (stresses on strong, long notes; line ends at rests).
  The review found it is not scorer-optimal: one-note moves raised the text mean by up to 0.02. Constraints: every syllable gets one or more
  contiguous notes, every note is used, and line breaks prefer rests. If a melody has fewer notes than the lyrics have
  syllables, G1 fails. That is a real failure: the melody cannot carry the words.
- **I draft with the validator in the loop.** That is the design's top choice (the Libretto pattern), with at most
  three rounds of fixes per draft. YuE2 gets no repair loop. The comparison therefore measures the two drafting
  *procedures* as the pipeline would use them, not raw model ability. The results doc must say so.
- **I wrote the scorer and also draft.** The scorer is committed before any draft is written, and the calibration
  tests do not use my drafts as the "good" reference.
- **Listening.** Both winners are rendered with the same simple deterministic synth (melody plus block chords) for a
  quick listen. Optionally, both go through `YuE2GenerateMusic` as fixed-prefix ABC, as an audio comparison through
  one renderer.

## Calibration (the scorer must discriminate)

- **Corruptions.** For each draft and each reference, apply five corruptions and assert that the targeted score
  drops:

  | Corruption | Score that must drop |
  |---|---|
  | Lyrics shifted by one note | `stress_fit` |
  | Pitches randomly perturbed within the scale | `conjunct` / `chord_tone_fit` |
  | Chord symbols shuffled | `chord_tone_fit`, `cadence` |
  | All durations set equal | rhythm group |
  | First phrase copied over every phrase | `literal_repeat` |

  Gates must reject syllable deletion and out-of-range transposition.
- **External reference.** "Silent Night": Gruber, 1818, with Young's 1859 English text, both public domain. It is
  encoded from the standard melody and must pass every gate. It is the "good" reference for the English prosody
  tests.
- **Limit.** There is no independent Russian reference yet, so the Russian prosody calibration relies on the
  corruptions only.

## Code

`scripts/music_spec/`:
- `abc_native.py`: YuE's parser, vendored;
- `lyrics.py`: syllables and stress;
- `score_spec.py`: gates, scores and selection;
- `align.py`: the DP aligner;
- `compare.py`: the D.1 agreement metrics;
- `corrupt.py`: calibration;
- `render_preview.py`: the simple synth;
- tests in `tests/music_spec/`.
