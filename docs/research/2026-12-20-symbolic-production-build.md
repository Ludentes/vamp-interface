---
status: live
topic: music-generation
---

# Symbolic route: production build and final songs (2026-12-20)

The lyric-import spike (`2026-12-20-lyric-import-spike.md`) said "go, with changes". This is the production
build: `scripts/music_symbolic/`, one CLI from a song spec draft to a mastered song, on CPU.

- The piano is a deterministic Chopin-nocturne part performed by Pianist Transformer through sfizz and
  Salamander.
- The vocal is a dry CHiAKi DiffSinger vocal through OpenUtau headless, with no RVC.
- The mix is mastered to −14 LUFS / −1 dBTP.
- QC fails loudly.

The full report, with every decision, the alternatives rejected and the QC tables, is
`exp_output/music_symbolic/report.md`. Rebuild with `exp_output/music_symbolic/reproduce.sh`.

## Results

Four songs were rendered and all pass QC:
- finals: `yue2/ru_s5` (rated 4.9) and `yue2/en_s5` (rated 4.6);
- unrated alternates: `staged/ru_S3` and `staged/en_S2`.

Common to all four:
- −14.0 LUFS, true peak −1.26 to −3.45 dBTP;
- 0 clipped samples, 0 master clicks;
- 0 syllables off their notes, 98–100 % of notes voiced on pitch;
- vocal vs piano median onset 0–6 ms.

Whisper turbo dry-vocal CER:

| Song | Dry CER |
|---|---|
| ru_s5 | 0.47 |
| ru_S3 | 0.34 |
| en_s5 | 0.30 |
| en_S2 | 0.31 |

## Beliefs this adds

- **Pianist Transformer's tempo map is note-level jitter, not phrasing.** Eighth-to-eighth jitter p95 is 23–27 %
  after rescaling to the spec bpm, and the line ends don't brake. The useful signal is its overall shape: a
  5-beat log smoothing, a ±8 % clamp, line-end ritardandi and a final ritardando give jitter p95 of 5–7 % and line
  ends 4–7 % slower.
- **Whisper WER can't gate RU singing from this voice.** It sits at 0.74–0.92 across models (large-v3, turbo,
  medium), a 12-semitone transposition, and breath vs no breath. Gate on gross failures (per-line CER, Whisper
  hallucination flags) plus a Whisper-free pYIN per-note voicing and pitch check. Transcribe per line: whole-file
  Whisper hallucinates subtitle credits over instrumental intros.
- **pedalboard's `Limiter` is JUCE's maximiser, not a ceiling.** It normalises its threshold to 0 dBFS and
  over-limited by about 3 dB. The master uses our own look-ahead peak limiter.
- **The stress marks matter in only a few places.** RU overrides 6 of 46 words (Да́ша ×2, Шопе́на, спеши́т, але́рты,
  в о́тпуске); EN overrides 4 of 69 ("every" as 2 syllables, "Dasha's" vowel).

## Open

- Kirill listens to the finals; ru_S3 is worth hearing next to ru_s5 on intelligibility.
- RU intelligibility: per-word phoneme hints for the unclear words.
- Only 4/4 meter is supported.
- The +6 LU vocal balance is fixed, not tuned per song.
- RVC remains optional and needs a licensed voice.
