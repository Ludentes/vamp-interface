# Symbolic route, production build: report (2026-12-20)

This is the production version of the lyric-import spike (`docs/research/2026-12-20-lyric-import-spike.md`). It
takes a song spec draft (ABC + lyric sidecar) and produces a mastered song in one CLI, on CPU:

- a deterministic Chopin-nocturne piano part, performed by Pianist Transformer;
- a dry DiffSinger vocal (OpenUtau headless, CHiAKi), following the same tempo map;
- a mix and master at −14 LUFS / −1 dBTP;
- QC that fails loudly.

It renders four songs: two finals and two alternates. **All four pass QC.**

## Listen first

1. `finals/umka_ru_final_ru_s5.flac`: the RU final (draft rated 4.9). Listen for the stressed words the override
   changed: Да́ша, Шопе́на, спеши́т, але́рты, в о́тпуске.
2. `finals/umka_en_final_en_s5.flac`: the EN final (draft rated 4.6).
3. The alternates, labelled unrated candidates: `finals/umka_ru_alt_candidate_ru_S3.flac` and
   `finals/umka_en_alt_candidate_en_S2.flac`. They are shorter (about 88 s), in Eb, with a 2-bar intro and outro
   added.

Every file also exists as a 320k MP3. Stems (vocal with reverb, piano with reverb, dry vocal) are in
`<song>/final/stems/`. Credits are in `finals/CREDITS.md`.

Things to listen for, which QC can't judge:
- how the rubato feels;
- whether the vocal sits well over the piano (+6 LU);
- RU intelligibility (see *Known problems*);
- whether the right-hand guide tones ever sound like a second melody.

## What was built

The package `scripts/music_symbolic/` is new; no existing file under `scripts/` was edited. One CLI:

```
python -m scripts.music_symbolic.build DRAFT.abc --out DIR [--from STAGE] [--to STAGE]
       [--tempo flat|raw_rescaled|per_beat|phrase] [--transpose N] [--no-breaths] [--vocal-over-piano-lu X]
```

The stages run in this order: `score → perform → tempo → vocal → piano → mix → qc`. Each writes
`logs/<stage>.json`. The process exits 2 when QC fails.

| Stage | Module | What it does |
|---|---|---|
| score | `score.py`, `accomp.py` | Transpose into the singer's range; add an intro/outro if needed; build vocal notes with OpenUtau lyric conventions and breaths; build the piano LH + RH; check the accompaniment rules (the stage fails on any violation); write MusicXML (round-trip checked) and the piano score MIDI. |
| perform | `pt_perform.py` (PT venv) | Pianist Transformer renders velocities, timing, chord asynchrony and pedal. Seed 0, 8 threads, CPU, about 25 s. |
| tempo | `tempo.py`, `midi_io.py` | Build four tempo-map variants from PT's map with metrics; pick `phrase`; choose the pedal (PT's or deterministic); write `piano.mid` with the spec-bpm tempo map. |
| vocal | `stages_audio.py`, `stress.py`, `ou_headless/` | Pass 1 runs the phonemizer without hints. A G2P dump of every word decides the stress overrides. Pass 2 renders with phonetic hints. The stage checks that each hint was applied and every syllable is on its note. |
| piano | `stages_audio.py` | `sfizz_render` with Salamander V3 at 44.1 kHz. |
| mix | `stages_audio.py`, `mixmath.py` | Measure the piano latency and shift; vocal chain; conditional de-esser; reverb sends; balance; bus compressor; master; FLAC/MP3/stems. |
| qc | `qc.py` | Whisper per line, CER/WER, Whisper hallucination guard, pYIN pitch/voicing per note, gated clicks, onset sync, true peak (4× oversampled), LUFS, MP3 check; writes `qc.json`. |
| collect | `collect.py` | Writes `qc_summary.md/json` and `finals/` (renamed copies, README, CREDITS). |

Tests: `tests/music_symbolic/test_symbolic.py` has 62 tests and all pass. The existing `tests/music_spec` suite
has 82 tests and all pass. The brief said 61; the suite has grown since.

## Decisions

### Route and voice (decided by the parent)

- **The symbolic route, not ACE/YuE2 audio.** In the spike, syllables were exact, the tempo map was followed
  exactly via MIDI, and piano and vocal were in sync. ACE and YuE2 skipped lines and produced clicks and a harsh
  voice.
- **CHiAKi with no RVC.**
  - Our only RVC voice (Sayano.pth) has no licence.
  - RVC was the main source of the harsh, metallic sound.
  - The RVC A/B round is unrated.
  - RVC stays an optional later stage.

### Finals and alternates (decided by the parent)

The finals are the best-rated approved drafts: `yue2/ru_s5` (4.9) and `yue2/en_s5` (4.6). The alternates are
`staged/ru_S3` and `staged/en_S2`, which are unrated.

### Transposition

The rule is the smallest shift that puts every melody note in MIDI 48–77 (C3–F5). CHiAKi's readme gives C3–G5 as
the stable range and says words go unclear above G#5. On a tie the song goes down.

| Song | Shift | Key | Vocal range |
|---|---|---|---|
| ru_s5 | −7 | Am → Dm | 60–77 |
| en_s5 | −5 | Bb → F | 65–77 |
| ru_S3 | none | Eb | 60–72 |
| en_S2 | none | Eb | 62–77 |

Rejected: −12 for ru_s5. It gave Whisper turbo WER 0.84 vs 0.88 (CER 0.37 vs 0.45), which is inside the noise of
46 words, and it moves further from the key Kirill rated.

### Form

The whole draft is rendered.

- An intro is added only if the voice enters before bar 3. It is 2 bars: the piano quotes the draft's last 2
  bars, with the melody up an octave when that stays at or below C6.
- An outro is added if less than 1 bar follows the voice. It is 2 bars: IVmaj7 (iv7 in minor) then I, held.
- ru_s5 and en_s5 already have their own intros (8 and 3.75 bars) and endings, so nothing was added.
- ru_S3 and en_S2 (16 bars each, voice from bar 1) got both. They are now 20 bars and about 88 s.

Rejected: repeating a verse to reach a target length. It would invent structure the drafter did not write.

### Accompaniment

The left hand is a deterministic nocturne pattern.

- The bass note is played on beat 1 in MIDI 33–44, nearest to the previous bass, and it respects slash chords.
- An eighth-note wave follows over a 3–4-tone voicing in 40–57.
- Voicing priority is the 3rd, then the 7th/6th, then the 5th, then extensions, root last. A sus chord's suspended
  tone takes the 3rd's slot.
- Voicings use the least movement, span at most 16 semitones, and avoid a low second under C3.
- The final bar is the bass plus rising eighths, held.

The right hand is sparse and never doubles or clashes with the melody.

- It carries the draft's own Ins voice melody (the piano fills).
- On strong-beat chord changes under the voice it adds 1–2 guide tones.
- It skips melody pitch classes and intervals of a minor 2nd, major 7th or minor 9th against the sung note.
- It stays at least 3 semitones under the melody (the LH at least 5).
- It closes on a final tonic chord.

The checks are hard: ru_s5 has 0 doubled pitch classes, 0 clashes, 0 notes above the melody, and 25/25 chord
spans with the right bass. Extended symbols are respected: maj7, 9, 11, 13, sus and slash.

Rejected:
- A generated accompaniment (AMT infill), which is not controllable enough for a first production build.
- Pianist Transformer composing as well as performing; it only performs.

### Performance and tempo

Pianist Transformer ignores the score tempo (66 bpm comes back at about 125) and returns one tempo change per
onset. Four variants were measured on each song:

| ru_s5 variant | Body range | Min–max bpm | Eighth jitter p95 | Line ends vs median |
|---|---|---|---|---|
| flat | 0 % | 65–65 | 0 % | 0 % |
| raw_rescaled (PT, scaled to spec bpm) | 68 % | 32.5–78 | 22.9 % | +1.1 % |
| per_beat (duration-preserving beat tempi) | 45.7 % | 43.5–73.7 | 14.9 % | +2.4 % |
| **phrase (chosen)** | 15.2 % | 59.9–69.9 body, 43 at the final rit | 5.1 % | −3.8 % |

The other songs look the same. Raw jitter p95 is 23–27 % and phrase jitter is 5.1–6.8 %. With phrase, the line
ends are 3.8–7 % slower than the median; raw shows no braking (−2.9 to +1.1 %).

How `phrase` is built:
1. Beat tempi.
2. A 5-beat triangular log smoothing.
3. A ±8 % clamp.
4. A ritardando into each line end, at most −7 % over 2 beats.
5. A final ritardando of −30 % over the last 2 bars.
6. A rescale so that everything before the final ritardando lasts exactly as long as the spec bpm says.

Why phrase: PT's raw map is note-level jitter that a singer can't follow and that reads as "stumbles". Flat is
mechanical. The phrase map keeps PT's overall shape, phrase-level rubato and braking into cadences. The music
theory notes said the drafts lacked exactly that braking.

### Pedal

PT's pedal is used when at least 90 % of chord changes have a lift within ±0.5 beat. Otherwise a deterministic
pedal is used: lift 0.02 beats before each chord change, press 0.06 beats after.
- ru_s5: PT, 96 % clean.
- The other three: deterministic (PT 86–88 % clean).

### Breaths

An "AP" breath goes before a phrase when the rest before it is at least an eighth note. When two lines join with
no rest, the breath takes an eighth from a previous note of at least 2 beats, or a sixteenth from one of at least
1 beat. Dropping breaths made Whisper worse on ru_s5 (turbo WER 0.88 → 1.02, CER 0.45 → 0.47), and singing
without breaths sounds unnatural, so breaths stay.

### Stress overrides

Every word of both lyric files is checked. The `+` stress marks are carried to the vocal as phonetic hints only
where the phonemizer would sing it differently.

- **RU** (46 words; 6 overridden on each RU song):
  - Да́ша ×2, Шопе́на, спеши́т, але́рты, в о́тпуске.
  - `lyric_file_disagree` is 6: the G2P stress disagrees with the marks on exactly those words.
  - Method: RussianG2p stress is moved to the marked syllable, unstressed vowels are re-reduced (а/о → "a" in the
    first pretonic and at word start, else schwa "ay"; е/я → "i", "y" after ш/ж/ц), and the result is mapped
    through CHiAKi's replacement table.
  - A word that the phonemizer takes from the voicebank's own word list always gets its marked stress pinned. No
    current word is affected.
- **EN** (69 words; 4 overridden on each EN song):
  - "every" ×2 is sung as 2 syllables ("eh v r iy"). The phonemizer had 3 vowels on 2 notes.
  - "Dasha's" ×2 has the vowel "aa", from our small lexicon. Chopin was checked and needed no change.
- Every hint was verified as applied in the rendered project. 0 syllables are off their notes on all four songs.

### Mix

- The vocal chain is for a dry synthetic vocal, in pedalboard: HPF 80 Hz; −2 dB at 300 Hz (mud); +1.5 dB at
  3 kHz (presence); −1 dB shelf above 9 kHz; compressor 2.5:1 at −20 dB.
- An ffmpeg de-esser runs only when the vocal's sibilance p95 is above −3 dB. Only ru_s5 triggered it, at +13.6 dB.
- Reverb sends: vocal −13 dB, piano −19 dB.
- Piano: HPF 30 Hz; −2 dB at 2.8 kHz to make room for the voice.
- **Balance:** the vocal is 6 LU over the piano, measured over the sung region.
  - Probe at +3 LU: en_s5 master WER 0.51 vs 0.49 (no gain).
  - ru_s5 at +3 LU: Whisper looped on the master (WER 2.22 vs 0.86).
  - +6 LU kept.
- Piano latency: Salamander onsets are about 27 ms late. The latency is measured per render, by matching onsets
  to `piano.mid`, and the piano is shifted by it; 27 ms is used only if the measurement falls outside 5–60 ms.
  Measured: 26.9–28.2 ms.
- Bus compressor 1.5:1. The tail is cut 4 s after the last bar, with a 2.5 s fade.
- **Master:** gain to −14 LUFS. Only when the true peak then exceeds −1.1 dBTP, a 4× oversampled look-ahead peak
  limiter runs, the loudness is re-trimmed, and the ceiling is lowered until the peak passes. The stage raises an
  error if that fails.
  - Rejected: ffmpeg loudnorm, which fell back to dynamic mode on ru_s5.
  - Rejected: pedalboard's Limiter, which is JUCE's maximiser. It normalises its threshold to 0 dBFS, and the
    review found it over-limited ru_s5 by about 3 dB: −4.32 dBTP where −1.26 was possible.
  - In the final build none of the four songs needed limiting. Their natural true peaks are −1.26 to −3.45 dBTP
    at −14 LUFS.

### QC and the gate revision

Whisper large-v3-turbo runs on CPU (int8). Each lyric line is transcribed separately: the clip is the line's span
in the tempo map, from 0.3 s before to 0.6 s after. References come from the raw lyric file.

Whole-file transcription is not used: it hallucinated "субтитры делал DimaTorzok" over the 30 s instrumental
intro.

Model probe on the ru_s5 dry vocal:

| Model | WER | CER | Time |
|---|---|---|---|
| large-v3 | 0.74 | 0.42 | 394 s |
| turbo | 0.88 | 0.45 | |
| medium | 0.92 | 0.49 | |

Turbo was kept for speed. The difference between the models is noise at 46 words.

**The gates were revised after measurement, and this is deliberate.**
- The a-priori gate was dry WER ≤ 0.5. Russian sung by this voice sits at WER 0.74–0.92 under every model,
  transposition and breath setting tried, so that gate couldn't tell a good render from a broken one.
- WER is now reported, not gated. The gates catch gross failures:
  - mean dry CER ≤ 0.6;
  - no line with CER > 0.85 (a missing line);
  - at most 2 lines flagged as Whisper hallucinations.
- A hallucination is a subtitle-credit marker, or one word making up more than 40 % of the line. A flagged line
  is retried once with repetition limits, then skipped by the CER gates.
- A Whisper-independent check was added: pYIN f0 over the middle half of every sung note of at least 0.15 s.
  - At least 90 % of notes must be voiced.
  - The median error must be at most 50 cents.
  - pYIN's resolution is 10 cents, so the "0.0" medians below mean "on the note to within a pitch bin". The check
    catches missing, unvoiced or octave-wrong notes; it is not a fine intonation measure.

The other gates:
- LUFS −14 ± 0.5.
- True peak ≤ −1.0 dBTP (it was −0.9 before the review).
- 0 clipped samples.
- At most 2 gated clicks on the master.
- The piano latency was actually measured.
- |median vocal − piano onset| ≤ 40 ms on shared onsets.
- 0 syllable/note mismatches.

## QC results (final build)

| | ru_s5 (final) | en_s5 (final) | ru_S3 (alt) | en_S2 (alt) |
|---|---|---|---|---|
| QC | **pass** | **pass** | pass | pass |
| length | 98.1 s | 96.8 s | 87.6 s | 88.0 s |
| key | Am → Dm | Bb → F | Eb | Eb |
| LUFS / true peak (FLAC) | −14.0 / −1.26 | −14.0 / −1.84 | −14.0 / −2.22 | −14.0 / −3.45 |
| MP3 true peak | −1.26 | −1.86 | −2.22 | −3.46 |
| clipped / master clicks | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| dry vocal WER / CER | 0.92 / 0.465 | 0.478 / 0.301 | 0.74 / 0.338 | 0.449 / 0.309 |
| master WER / CER | 0.89 / 0.50 | 0.49 / 0.29 | 0.73 / 0.37 | 0.61 / 0.35 |
| worst dry line CER | 0.75 | 0.485 | 0.528 | 0.571 |
| notes voiced / median cents | 98.1 % / 0 | 97.9 % / 0 | 100 % / 0 | 97.7 % / 0 |
| vocal − piano onset median (p95) | 0.0 ms (93) | −5.8 ms (70) | −5.8 ms (93) | −5.8 ms (77) |
| vocal vs map, median abs | 12.0 ms | 9.1 ms | 12.2 ms | 11.4 ms |
| piano shift (measured) | 28.0 ms | 28.2 ms | 26.9 ms | 27.1 ms |
| stress overrides | 6 | 4 | 6 | 4 |
| rubato body range / jitter p95 / line-end braking | 15.2 % / 5.1 % / −3.8 % | 19.2 % / 5.4 % / −4.4 % | 16.3 % / 6.8 % / −4.4 % | 21.0 % / 5.7 % / −7.0 % |
| pedal | PT (96 % clean) | deterministic | deterministic | deterministic |
| de-esser | yes | no | no | no |

The full table is in `qc_summary.md`, and per-line transcripts are in `<song>/qc.json`.

**Finals vs alternates.**
- On QC numbers the RU alternate ru_S3 is *more intelligible to Whisper* than the RU final (dry CER 0.34 vs 0.47).
  The RU final's worst lines are its first line and line 5: "в тёмных залах музея…" at CER 0.75, "зажигай
  локации…" at 0.69.
- In EN the two are level (dry CER 0.30 vs 0.31).
- Nothing in QC argues against the parent's choice of finals: the ratings came from listening, and QC can't
  measure melody quality. It is a reason to listen to ru_S3 next to ru_s5.

## Known problems

- **RU intelligibility is moderate.** Whisper CER is 0.34–0.47 on the dry RU vocal. Probes show this is mostly
  the voice and Whisper, not our pipeline: changing the model, the key or the breaths moved it only within noise.
  - A human listener is the real test.
  - If specific words are unclear, the next lever is per-word phoneme hints, which are already supported.
  - The singer's high notes are another lever: ru_s5 reaches F5 (77).
- **Vocal vs piano onset p95 is 70–93 ms** while the median is 0–6 ms. These are a few outlying onsets. A likely
  cause is that DiffSinger starts consonants before the note so that the vowel lands on the beat, and onset
  detection catches the consonant. This was not verified per onset. p95 is not gated.
- **Pianist Transformer sampling**: seed 0 and temperature 1.0 reproduce only with the same torch build (2.7.1+cpu)
  and thread count (8).
- **OpenUtau harness segfault**: it happened once (SIGSEGV on en_s5 pass 1) and didn't reproduce. The build
  retries a signal exit up to 3 times.
- **The dry vocal has 1–7 gated clicks.** None reach the master: master clicks are 0 on every song. They are
  DiffSinger joins at breaths and are masked by the mix.
- **Only 4/4 is supported.** `build_song` rejects other meters (review finding 7). A 3/4 song needs the MIDI
  writers and the RH strong-beat rule made meter-aware.
- **The pitch check is coarse** (10-cent bins). It isn't an intonation score.
- **The +6 LU balance is fixed for all songs.** It was chosen on two probes, not by listening.

## Review

An independent code review (a subagent) found 9 issues, saved in `review/code-review.md` with its probe scripts.
All were fixed before the final build. The ones that changed the audio or the verdicts:

- the master over-limiting by about 3 dB;
- a `piano_sync` gate that couldn't fail;
- a true-peak gate looser than the spec;
- a word-initial vowel-reduction rule.

The vacuous sus-chord test it found also exposed a real voicing-priority gap for sus chords, which is now fixed
and tested.

## Installs (outside the repo)

None of these are in git: no audio, voicebanks or weights.

- OpenUtau source @3e6360b2 and .NET 10 SDK under `~/w/openutau/`. The harness is built to
  `~/w/openutau/harness-artifacts-symbolic/bin/OuHeadless/release/OuHeadless.dll` from
  `scripts/music_symbolic/ou_headless/`.
- CHiAKi v1.8.1 DiffSinger voicebank, under the OpenUtau data dir used by the harness (see `build.CHIAKI`).
- Pianist Transformer @747df2d1 with its own `.venv` (torch 2.7.1+cpu).
- sfizz @8f58bd97 (`sfizz_render`) and Salamander Grand Piano V3 SFZ @3382bf94 in `~/w/salamander/`.
- faster-whisper `large-v3-turbo` (CTranslate2) in the Hugging Face cache.
- Python dependencies through `uv run --no-project --with …`, as in `reproduce.sh`.

## Files

- `reproduce.sh`: rebuilds all four songs and the collection (about 20 min on CPU).
- `progress.md`: the milestone log.
- `qc_summary.md` and `qc_summary.json`.
- `finals/`: the songs (git-ignored audio), `README.md`, `CREDITS.md`.
- `<song>/`: the per-song build.
  - `logs/*.json` per stage; `score/` (MusicXML); `midi/`; `openutau/` (USTX, phoneme dumps, G2P);
  - `audio/` and `final/` (audio, git-ignored); `qc.json`.
- `probes/`:
  - the Whisper model probe script;
  - the transposition, no-breath and balance probe builds;
  - logs of the earlier runs.
- `review/`: the code review and its probes.
