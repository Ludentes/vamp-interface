# TeleMelody spike: report (2026-12-20)

## Verdict
TeleMelody runs locally, on CPU, in about 2 s per section, including model load. Getting there took three fixes, all of them kept in helpers/ and none of them edits to the upstream code:
1. The lyric2rhythm checkpoints on Hugging Face were saved by a newer fairseq (`cfg`, `args=None`), and fairseq 0.10.2 cannot load them. `helpers/convert_ckpt.py` moves the cfg Namespace into `args`.
2. The template2melody fairseq dictionaries (`dict.trend.txt`, `dict.notes.txt`) are not shipped anywhere. `helpers/setup_dirs.py` regenerates them with gen.py's `gen_dictionary` logic. The order is verified: the embedding sizes match (110 source, 436 target), and a chord-following probe (`helpers/probe_chords.py`) plays the right chord tones (C: -> C/G/E, F: -> C/A/F, G:7 -> G/F, A:m -> A/E/C, MIN E:7 -> E/D).
3. upstream `infer_en.py` is broken for English: it runs the syllable line through `clean()`, a Chinese-only helper that deletes all spaces, so the template collapses to `MAJ` and the script crashes (`min() arg is an empty sequence`). `helpers/run_en.py` is a copy that drops the `clean()` call and adds seeding and raw-output logging.

The miditoolkit charset patch the README asks for is already in miditoolkit 0.1.16, so no patch was needed.

Musically the output is weak. It is monotone, with long runs of the same pitch, and the EN rhythm is full of sixteenth notes and odd sixteenth offsets. It scores clearly below every rated draft on our scorer.

## Install
- Location: /home/newub/w/telemelody. muzic sparse clone at commit 2b87396 (telemelody/ only). Checkpoints are in ckpt/ (HF msramuzic/telemelody, HTTP 200; sha256 in progress.md / below). The venv is .venv (uv, Python 3.8, torch 1.13.1+cpu, fairseq 0.10.2, numpy 1.23.5, miditoolkit 0.1.16, pronouncing).
- Hardware: CPU only (12 threads). The machine has an RTX 5090, but it was not used.
- Checkpoint sha256: lyric2rhythm_en 19c43136..., lyric2rhythm_zh 81ba4f2e..., template2melody 4d2526a0...
- Re-run everything: `exp_output/song_spec/telemelody/helpers/reproduce.sh`

## Wall times (CPU)
| run | wall |
|---|---|
| shipped EN test example ("crazy little thing called love") | 1.8 s |
| EN umka verse (51 syllables), per seed | 1.9-2.1 s |
| EN umka chorus (37 syllables), per seed | 1.8-2.0 s |
| RU template2melody verse (51 notes), per seed | 1.6-1.9 s (model load ~0.2 s, generation ~0.5 s) |
| RU chorus (43 notes), per seed | 1.6 s |
| install (venv + torch + fairseq + checkpoints) | ~2 min |

## How it works (as run)
- The EN pipeline goes CMU-syllable tokens -> lyric2rhythm -> one beat index (0-3) per syllable. `adapt()` then re-times it, and a sub-phrase with the same syllable count reuses the earlier rhythm. Next comes the template, then template2melody, and finally `adapt_e()`. That last step clamps pitches into MIDI 60-83, removes some odd 16th positions, removes rests inside words and drops empty bars. The result is exactly one note per input syllable (`e[:word_num]`), so the syllable-to-note mapping is one to one, with no melisma.
- `[sep]` closes a sub-phrase. Seps alternate `,` / `.`, and the last note before them gets HALF / AUT respectively. I put one `[sep]` per lyric line, so lines 1 and 3 get HALF and lines 2 and 4 get AUT.
- Chords: one entry per "bar". The script advances bars when the predicted beat index wraps, plus one at every sub-phrase. Training normalised every song to C major / A minor, so chords and keys must be given in C (or Am) and the output transposed back. The EN script hardcodes `MAJ`.
- EN syllable input: CMU phones without stress digits, with unstressed AH written as `ax` (as in the training dict). Phones are joined by `_`, and continuation syllables carry the prefix `@@`. Example: `k_r_ey_z @@iy l_ih_t @@ax_l`. `helpers/build_en_input.py` builds these from our stress-marked lyric file and keeps our syllable split. Exceptions:
  - "every" has 3 CMU vowels for our 2 syllables, so the last two were merged.
  - Dasha and Chopin are not in CMUdict and were coded by hand.
  - 7 tokens were outside the 4780-syllable vocabulary and were trimmed to an in-vocabulary prefix (e.g. `k_ow_d` -> `k_ow`). This only affects rhythm prediction.
  The mapping is in outputs/en_inputs/syllable_map.json.

## Template token format (for generating our own templates)
Source sequence = one tonality token, then 3 tokens per melody note: `Chord_<root>:<kind>  <cadence>  BEAT_<b>`.
- Tonality: `MAJ` or `MIN`. Everything is in C major / A minor: transpose your harmony into C (or Am) before building the template, and transpose the output back.
- Chord: `Chord_<root>:<kind>`. Roots: C C# D Eb E F F# G Ab A Bb B. Kinds: `` (major, so `Chord_C:`), `m`, `+`, `dim`, `7`, `maj7`, `m7`, `m7b5`. No-chord is `Chord_N.C.`. In training the chord is the one under the note's half bar (Magenta chord inference, 2 chords per bar).
- Cadence: `NOT`, `HALF` or `AUT`. In training, a note is HALF/AUT when the next onset is at least 1.5 beats later and the note lasts at least 1 beat. It is AUT if the gap is at least 2 beats and the note is the tonic, or the chord is I (C:/C:maj7, or A:m/A:m7 in minor). Otherwise it is HALF. So a cadence token asks for a long note followed by a gap.
- `BEAT_<b>`: b = 0-3, the quarter-note beat index inside a 4/4 bar on which the note starts. Several notes can share a beat (sixteenths). A decrease in b means a new bar. The template does NOT fix the position within the beat or the duration; the model chooses them.
- Target (model output) = 4 tokens per note: `Bar_<n> Pos_<p> Pitch_<midi> Dur_<d>`. Pos and Dur are in sixteenths (Pos 0-31, Dur 1-16). Bar is relative to the first note.
- Example (start of our RU verse, `outputs/ru_templates/verse.template.json`):
  `MAJ Chord_C: NOT BEAT_0 Chord_C: NOT BEAT_0 Chord_C: NOT BEAT_1 Chord_C: NOT BEAT_1 Chord_C: NOT BEAT_2 ... Chord_G:7 HALF BEAT_0`
  Its output starts: `Bar_0 Pos_0 Pitch_65 Dur_2 Bar_0 Pos_2 Pitch_65 Dur_2 ...`
- Decoding as upstream: sampling, top-k 10, temperature 0.5, beam 1, `min_len=(len(src)-1)*4//3`. Keep only tokens matching the Bar/Pos/Pitch/Dur cycle, sort the notes, and truncate to the template's note count. `helpers/run_t2m.py` does all this for any template JSON with keys `trend`, `chords`, `align_idxs` (indices of word-initial notes).

## RU template rules (helpers/ru_template.py)
- One note per syllable, on an eighth-note grid. Stressed syllables fall on beats.
- The first stressed syllable lands on the line's first downbeat, and the unstressed syllables before it form a pickup.
- The last stressed syllable lands on a strong beat (beat 1 or 3) and is held to the end of the line, for at least 2 beats.
- A line ending in `,` or `:` gets HALF; a line ending in `.` gets AUT; every other note gets NOT.
- Harmony in C (then +3 to Eb):
  - HALF lines: I ... IV | V
  - AUT lines: IV ... V | I
  (one chord per bar)

The model only sees the beat index, so it picks its own positions and durations; those are ru_T*. To show what our own rhythm stage would give, ru_T*g keeps the model's pitches but puts them on our grid.

## Scores (score_spec means; sub-scores in outputs/score_spec.json)
| draft | text | melody | rhythm | harmony | phrase_check flagged lines | rating |
|---|---|---|---|---|---|---|
| telemelody/en_T1 | 0.88 | 0.77 | 0.64 | 0.77 | 4/8 (+ last note not on home note, 0 % lines end by step) | - |
| telemelody/en_T2 | 0.86 | 0.80 | 0.63 | 0.76 | 4/8 | - |
| telemelody/en_T3 | 0.74 | 0.53 | 0.80 | 0.73 | 4/8 | - |
| telemelody/ru_T1 | 0.73 | 0.63 | 0.59 | 0.79 | 1/8 (+ 38 % lines end on a beat; not home) | - |
| telemelody/ru_T2 | 0.74 | 0.90 | 0.70 | 0.80 | 1/8 (+ 25 % lines end stable; not home) | - |
| telemelody/ru_T3 | 0.77 | 0.82 | 0.52 | 0.85 | 1/8 | - |
| telemelody/ru_T1g (our grid) | 0.82 | 0.63 | 0.64 | 0.88 | 0/8 (not home) | - |
| telemelody/ru_T2g (our grid) | 0.82 | 0.90 | 0.64 | 0.85 | 0/8 | - |
| telemelody/ru_T3g (our grid) | 0.82 | 0.82 | 0.64 | 0.95 | 0/8 | - |
| claude/en_A | 1.00 | 0.90 | 0.88 | 0.94 | 0/8 | approved, 4.0 |
| kimi/en_C | 0.96 | 0.89 | 0.86 | 0.91 | - | rejected, 3.0 |
| yue2/en_s5 | 0.96 | 0.89 | 0.85 | 0.84 | - | approved, 4.6 |
| claude/ru_A | 1.00 | 0.92 | 0.72 | 0.96 | 0/8 | rejected, 3.0 |
| kimi/ru_A | 0.91 | 0.89 | 0.81 | 0.91 | - | rejected, 3.5 |
| yue2/ru_s5 | 0.91 | 0.88 | 0.77 | 0.96 | - | approved, 4.9 |

Key sub-scores:
- TeleMelody EN stress_fit is 0.47-0.76 and chord_tone_fit 0.39-0.53, against 1.00/1.00 for en_A.
- RU rhythm monotony is 0.25-0.57, against 0.70-0.84 for the rated drafts.
- On our grid, the RU cadence score rises to 1.00 and ru_T3g reaches harmony 0.95.
- Even on our grid, RU stress_fit stays at 0.69. I did not dig into why: the stressed syllables are on beats, but they are often short or low.

All TeleMelody drafts pass the gates. None is non-dominated against the existing drafts.

## Caveats
- bpm 80 is TeleMelody's own tempo; the drafts use 56-66.
- EN chords: only the first chord of each en_A bar is used, because TeleMelody takes one chord per "bar", and its bar counter drifts with the beat-wrap heuristic. The chords: line in the converted .lead is what the model was actually conditioned on.
- The EN verse and chorus were run as separate songs, so the chorus resets the bar counter.
- Pitches are clamped to C4-B5 before the +3 transposition, which gives a range of Eb4-D6. ru_T2 reaches C6.
- No audio was rendered and nothing was rated by ear.

## Files
Helpers (exp_output/song_spec/telemelody/helpers/):
- setup_dirs.py: lays out the checkpoints and regenerates the template2melody dicts.
- convert_ckpt.py: converts the new-fairseq checkpoints for fairseq 0.10.2.
- run_en.py: the fixed and logged copy of infer_en.
- build_en_input.py: lyric file -> CMU syllable tokens, lyric.txt and chord.txt.
- ru_template.py: rule-based lyric -> template.
- run_t2m.py: runs template2melody alone.
- to_lead.py: TeleMelody notes -> .lead; `--grid` uses our rhythm.
- probe_models.py, probe_chords.py: probes.
- reproduce.sh: re-runs the whole spike.

Outputs (exp_output/song_spec/telemelody/outputs/):
- en_test/: shipped example MIDI and raw.
- en_inputs/: our EN inputs and the syllable map.
- en_s{1,2,3}/{verse,chorus}/: MIDI and raw.json with beats, trend, notes and final notes.
- ru_templates/{verse,chorus}.template.json
- ru_s{1,2,3}/{verse,chorus}.raw.json
- score_spec.json, score_spec_reference_drafts.json, phrase_check.json, phrase_check.txt

Drafts (data/song_spec/drafts/telemelody/): en_T1-3, ru_T1-3 and ru_T1g-3g, each as .lead, .abc and .lyrics.json.

Sources (docs/research/sources/2026-12-20-telemelody-spike/): HF model API and page, the GitHub telemelody tree, infer_en.py and gen.py.

Outside the repo: /home/newub/w/telemelody/ (clone, checkpoints and converted checkpoints, venv, inferrence/{checkpoints,data-bin,data/en/umka,results}).
