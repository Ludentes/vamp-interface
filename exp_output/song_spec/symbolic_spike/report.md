# Lyric-import and shared-tempo spike: report (2026-12-20)

The question: can the song spec go down the symbolic route, with Cyrillic syllables on the right notes and the
vocal and piano in sync? The vocal path is score → OpenUtau + DiffSinger CHiAKi (guide vocal). The piano path is
score → sfizz + Salamander. Both share one rubato tempo map from Pianist Transformer. Everything ran on CPU, with
no GPU and no ComfyUI.

Plan item: `docs/research/2026-12-20-music-studio-pipeline-design-v2.md`, *Plan, cheapest decisive step first*,
item 2.

## Verdict

**Go, with changes**, for the one-verse spike (plan item 3). Lyrics, tempo and sync all work when the tempo map
reaches OpenUtau through MIDI (or our harness) and not through MusicXML `<sound tempo>`. The changes are listed
under *Changes the next step needs*.

| Check | Result |
|---|---|
| (a) Cyrillic syllables on the right notes | **0 / 51** notes wrong. All 26 words were rebuilt correctly on import, and every vowel starts at its own note's onset. |
| (b) Tempo changes honoured | With the map delivered by MIDI: OpenUtau's note times match the map **exactly (0.0 ms max)**, and the rendered vocal fits the rubato map (median 8 ms), not flat 66 bpm (191 ms). MusicXML alone carries **one tempo per bar** (p95 60 ms off). |
| (c) Piano and vocal onsets agree | Piano: a constant **+27 ms** attack/detector latency (p95 31 ms). Vocal against the map: median **10.8 ms**, p95 **37 ms**. Vocal minus piano, after removing that constant: median **13 ms**, p95 **40 ms**, which is the detector's own noise on a flat render (9 / 75 ms). |
| (d) `<alter>0.5</alter>` | **Truncated** to G4: tone 67, tuning 0, no warning (`(int)note.Pitch.Alter`). OpenUtau's own `UNote.tuning` field does work: +50 cents rendered at **+49.2 cents** (+0 gave −0.8). |

I can't listen to audio, so nobody has judged how the result sounds. The preview is
`audio/preview_mix.wav` and is waiting for Kirill's listen.

## What was installed

Everything is outside the repo, under `/home/newub/w/`:

| Component | Version / pin | Where | How |
|---|---|---|---|
| OpenUtau (source) | `github.com/openutau/OpenUtau` @ `3e6360b23c169fbb42e15c5ced8de7daa0ebbeb5` (2026-12-19), the same pin as the conditioned-vocal archive | `/home/newub/w/openutau/src` | git clone. Only Core is built, by the harness. |
| .NET SDK | 10.0.405 | `/home/newub/w/dotnet/sdk` | `dotnet-install.sh --channel 10.0`, no root |
| CHiAKi voicebank | v1.8.1 (2026-12-10). `Chiaki.zip` sha256 `3fed3be7…68ef8` matches the official `SHA256SUMS` | `/home/newub/w/openutau/xdg-data/OpenUtau/Singers/Chiaki` (zip kept in `/home/newub/w/openutau/singers/`) | HF `resolve/v1.8.1/Chiaki.zip` |
| Pianist Transformer | code @ `747df2d12291e37f6638b39f1b71517e579ad48c`; weights `yhj137/pianist-transformer-rendering` @ `8f1568201d1ec035c73939d5a67c5168c0b80221` (Apache-2.0) | `/home/newub/w/pianist-transformer/{src,.venv}` | uv venv on Python 3.11 with torch 2.7.1+cpu, transformers 4.54.0, accelerate 1.10.1, miditoolkit 1.0.1. Weights fetched with the repo's own `download_model` |
| sfizz | @ `8f58bd979305f454989c9c783c6ec0a21fe8dc41` (2026-12-20), the same pin as the symbolic-music archive | `/home/newub/w/sfizz/build/clients/sfizz_render` | cmake Release with `-DSFIZZ_JACK=OFF -DSFIZZ_RENDER=ON -DSFIZZ_SHARED=OFF -DENABLE_LTO=OFF` |
| Salamander Grand Piano V3 SFZ | `sfzinstruments/SalamanderGrandPiano` @ `3382bf9496bba2486f5ab0de55a264d1dfc38404` (CC-BY 3.0, 1.4 GB) | `/home/newub/w/salamander/sfz` | shallow git clone (the repo has no releases: the API returns `[]`) |

### Licences, checked for this use

- **CHiAKi** (`terms.txt` inside the voicebank, English section). These uses are allowed:
  - making works and selling them;
  - using it as a guide vocal and converting it with RVC;
  - embedding it in singing voice editors.

  Forbidden: extracting the weights to train, merge or port them into other models. The harness runs the `.onnx`
  files through OpenUtau's own renderer, unmodified, so no weights are extracted. Credit line: "Vocal: CHiAKi
  (DiffSinger)", or "Guide Vocal: CHiAKi (DiffSinger)" after RVC conversion.
- Salamander: CC-BY 3.0, with credit to Alexander Holm.
- sfizz: BSD-2.
- Pianist Transformer: Apache-2.0.
- OpenUtau: MIT.

### Headless path for OpenUtau

OpenUtau has no CLI render; the conditioned-vocal report says the same. I used the library route instead:
`scripts/ou_headless/` is a roughly 150-line .NET console app built against `OpenUtau.Core`. In order, it:

1. initialises `ToolsManager`, `DocManager` (with a main-thread message pump) and `SingerManager`;
2. imports with OpenUtau's own `Formats.ReadProject`, which runs `MusicXML.LoadProject` / `MidiWriter.LoadProject`;
3. sets singer = CHiAKi, phonemizer = `DiffSingerRussianPhonemizer` (DIFFS RU) and renderer = DIFFSINGER;
4. saves a `.ustx` and opens it as the GUI would;
5. waits for the work graph's live phonemes and render phrases, then dumps them;
6. exports through `PlaybackManager.RenderMixdown`, the GUI's export path.

The run uses `OnnxRunner = CPU` with `CUDA_VISIBLE_DEVICES=""`, and the CHiAKi-recommended steps: acoustic 20,
variance 40, pitch 10. Data and cache directories go to `/home/newub/w/openutau/xdg-*` through `XDG_DATA_HOME` and
`XDG_CACHE_HOME`.

Two optional flags:
- `--tempo-from X.mid` replaces the imported tempo map with the one in a MIDI file, read by OpenUtau's MIDI tempo
  parser.
- `--tuning i:cents` sets `UNote.tuning` on one note.

A render takes about 17–22 s on CPU for the 29 s verse.

Caveat: this pinned OpenUtau has been heavily refactored (`ProjectDoc`, `WorkGraph`, `AppSession`). The harness
uses internal APIs, so it is tied to this commit.

## What was run

`scripts/reproduce.sh` reruns everything. Its steps:

1. **Score** (`make_score.py`, using the repo's `scripts/music_spec` spec loader and `to_musicxml.to_score`, not
   edited). It keeps bars 1–8 of `ru_S1` (the verse: 51 notes, 26 words, F minor, 66 bpm) and writes:
   - `verse.musicxml`;
   - `verse_alter.musicxml`, in which note 9 (G4 «на») gets `<alter>0.5</alter>`;
   - `piano_score.mid`: a left hand of broken eighths (root, 5th, octave, 10th…; 7ths are used on C7), with
     pedal on each chord. It covers the 14 chords of the chord track.

   music21 validation (`validation.json`): 51/51 notes, pitches and durations equal after the round trip, and
   51 syllables equal to lines 1–4 of `ru_S1.lyrics.json` (syllabic: 17 begin, 8 middle, 17 end, 9 single).
2. **Performance** (`perform_piano.py`): `batch_performance_render` (seed 0, temperature 1.0, top_p 0.95, CPU,
   4.9 s), then `map_midi`, giving `piano_mapped.mid` with 61 tempo changes, one per eighth.
3. **Shared map** (`shared_tempo.py`). Pianist Transformer picks its own global tempo; see *Problems found*. Its
   map came back at a median of 128 bpm for a 66-bpm score, so every tempo is multiplied by one factor (0.514) so
   that the verse lasts exactly as long as at 66 bpm. The rubato shape is kept: **56–80 bpm, median 65.8**; bar
   means are 62.4 / 65.6 / 65.4 / 66.2 / 66.5 / 68.6 / 64.5 / 69.4. The script writes:
   - `piano_shared.mid`;
   - `vocal_shared.mid`: UTF-8 lyric events in the note track, following OpenUtau's convention (the word on its
     first note, `+` on the following notes of the word);
   - `verse_bar_tempo.musicxml`: one `<sound tempo>` per bar, the most MusicXML import can carry.
4. **Piano audio**: `sfizz_render --sfz "Salamander Grand Piano V3.sfz" --midi piano_shared.mid -s 44100` gives
   `audio/piano.wav` in 0.6 s.
5. **Vocal audio**: the harness, run on six inputs. Results go to `project/openutau/<name>.{import.json,
   phonemes.json,ustx,log}` and `audio/<name>.wav`.
   - `vocal_xml_shared`: `verse.musicxml` plus `--tempo-from vocal_shared.mid`. **This is the main render.**
   - `vocal_midi_shared`: `vocal_shared.mid` through the MIDI import. Its notes, lyrics and tempos are identical
     to the main render, and the WAV is **bit-identical**.
   - `vocal_xml_bartempo`: MusicXML with one tempo per bar.
   - `vocal_xml_flat`: plain MusicXML at 66 bpm.
   - `alter_probe`: import only.
   - `vocal_xml_shared_tuning50`: the main render with `--tuning 9:50`.
6. **Checks and mix** (`measure.py`) write `project/measure.json` and `audio/preview_mix.wav`. The mix is a plain
   sum: the piano sits 6 dB under the vocal by RMS (a +10 dB gain, because the Salamander render is quiet), and
   the result is peak-normalised to −1 dBFS.

A full rerun of `reproduce.sh` gave a byte-identical `tempo_map.json` and the same `measure.json` on every key.
Pianist Transformer samples, so this holds for the same torch build and thread count.

## Results

### (a) Syllables on notes

- **Import.** OpenUtau's MusicXML importer joins `syllabic` begin/middle/end into the whole word on its first note
  and puts `+` on the rest, for example «экспонаты» on notes 7–10. All 26 words matched the joined syllables of
  the spec; there were 0 mismatches. The MIDI route, with the same lyrics written as word + `+`, gave identical
  notes.
- **Phonemizer.** DIFFS RU puts the vowels of a word on its notes. The vowel count equals the note count for all
  26 words, and every vowel starts inside its own note: **0 / 51 mismatches**. Each vowel starts at the note onset
  to the millisecond; consonants come before it.
- **Not checked by (a), but found:** stress. In this phoneme set a lowercase vowel appears to mark the stressed
  syllable, with `A`, `E` and `Y` reduced. That is my reading of the output, not documented. Under that reading,
  the G2P misstresses about 3 of 26 words:
  - «даша» → `d A sh a` (should be Да́ша);
  - «шопена» → `sh a pj E n a` (should be Шопе́на);
  - «спешит» → `s pj e sh Y t` (should be спеши́т).

  The lyrics file already marks stress with `+`; it is lost in the syllable sidecar. The full phoneme list per word
  is in `measure.json` → `a_vocal_xml_shared.phonemes_by_word`.

### (b) Tempo honoured

**OpenUtau's own note times against the shared map** (`TimeAxis.TickPosToMsPos` on the imported project):

| Route | Median | p95 | Max |
|---|---|---|---|
| MusicXML lyrics + tempo from MIDI | 0.0 ms | 0.0 ms | 0.0 ms |
| MIDI import (lyrics + tempo map) | 0.0 ms | 0.0 ms | 0.0 ms |
| MusicXML with one `<sound tempo>` per bar | 14.2 ms | 60.2 ms | 70.6 ms |
| MusicXML flat 66 bpm | 210.6 ms | 267.6 ms | 271.6 ms |

The cause is in the code: `MusicXML.MeasureBPM` returns the **first** `<sound tempo>` of a measure and places it at
the measure start. A mid-bar tempo change can't survive MusicXML import. The MIDI import keeps every change as a
double bpm.

**Rendered audio.** Pitch-transition onsets were detected with pYIN on 48 of the 51 notes; repeated pitches are
skipped.

| Render | vs the shared rubato map | vs flat 66 bpm |
|---|---|---|
| main (rubato) | median **8.0** ms, p95 86.8 ms | 190.6 ms |
| flat | 214.0 ms | median **7.2** ms, p95 23.2 ms |
| per-bar | 22.1 / 99.0 ms | 194.1 ms |

So the renderer sings the tempo map it is given.

### (c) Onsets after rendering

Expected times come from the shared map. Onsets were detected with librosa (spectral flux, hop 256 at 44.1 kHz).

- **Piano against the map:** 64/64 onsets found. Every onset is late by the same amount: median **+27.3 ms**
  (signed), p95 31.4 ms, max 35.6 ms. That is attack and detector latency, not drift. The first Salamander note
  makes sound at about 9 ms and reaches half its peak at 20 ms.
- **Vocal against the map:**
  - flux onsets: median 10.8 ms, p95 37.0 ms, signed +0.4 ms (n = 50);
  - pitch onsets: median 8.0 ms, p95 86.8 ms (n = 48).
  - Calibration: the same detector on the flat render against the flat map gives 9.1 / 75.2 ms, so the tails are
    detector noise and not sync error.
- **Vocal minus piano, on shared beats.** Every vocal onset falls on the piano's eighth grid.

  | Vocal onsets | Raw (median / p95) | After removing the piano's constant 27.3 ms |
  |---|---|---|
  | flux | −29.0 / 66.2 ms | **13.3 / 39.6 ms**, signed −1.7 ms |
  | pitch | −34.8 / 123.1 ms | 7.5 / 95.8 ms |

- **Tempo-mapping precision.** `map_midi` rounds every tempo to an integer bpm. That puts the mapped onsets a
  median 15.6 ms (max 18.4 ms) from Pianist Transformer's raw performance. Both stems are rendered from the mapped
  file, so this does not affect sync. It only means the piano is not exactly the model's performance.

### (d) Quarter-tone through the import

`<alter>0.5</alter>` on G4 imports as tone 67 with tuning 0. That is a silent truncation toward zero
(`(int)note.Pitch.Alter`, `MusicXML.cs`), so −0.5 would also become 0. The same OpenUtau has a per-note `tuning`
field in cents that feeds `AdjustedTone` into the pitch curve. Setting it to +50 rendered at **+49.2 cents**
against +0 at −0.8 cents (median f0 over the middle half of the note). The microtone route therefore exists in
OpenUtau already; the MusicXML importer just never fills it.

## Problems found

- **No headless OpenUtau render**, so I wrote the harness. It depends on this OpenUtau commit's internal API.
- **MusicXML import keeps one tempo per measure.** Rubato has to come in by MIDI, or by our harness or `.ustx`.
- **Pianist Transformer does not follow a slow score's tempo.** Only pitch tokens are forced; timing is the
  model's choice. Probe (`project/probe_pt_tempo.json`, median performed bpm, two seeds each):

  | Score bpm | Performed bpm |
  |---|---|
  | 40 | 82–90 |
  | 66 | 122–128 |
  | 100 | 135–146 |
  | 132 | 147–214 |

  Its map has to be rescaled to the spec's bpm, as was done here. This is a property of the model, not a bug; the
  report's "use `map_midi` as the spec tempo map" needs that rescaling step.
- **Rubato granularity.** The map changes tempo on every eighth, and the shared map swings 56–80 bpm between
  neighbouring eighths. That is micro-timing more than phrase rubato. Nobody has listened yet to judge whether a
  sung line under this map sounds natural or jittery. Smoothing the map (per beat or per half-bar), then rendering
  both stems from the smoothed map with the model's velocities and pedal kept, is the obvious variant if it
  sounds jittery.
- **Russian stress** errors from the G2P, on about 3 of 26 words.
- A `uv run` in the reproduce shell stalled once while downloading `llvmlite` and `scipy`. I killed it and reran
  the measure step. The first run of `reproduce.sh` needs network for the uv environments.
- `sfizz_render` writes a 49 s file for a 29 s verse: the release tails. The mix is padded to the longer stem.

## Changes the next step needs

1. **Carry the tempo map into OpenUtau by MIDI.** The options are the vocal MIDI import, or MusicXML for lyrics
   plus the tempo from MIDI (the harness `--tempo-from`, bit-identical). Don't use `<sound tempo>` for rubato. If
   OpenUtau becomes the production renderer, either fix this upstream (MeasureBPM per `<offset>`) or keep the
   harness.
2. **Rescale Pianist Transformer's map to the spec bpm**, as `shared_tempo.py` does. Decide by ear whether to
   smooth it.
3. **Microtones:** read decimal `alter` ourselves and write `UNote.tuning` in cents (or `PITD`). Measured to work
   (+49.2 cents). Don't rely on the importer.
4. **Stress:** carry the `+` stress marks from the lyrics file into the vocal. The options are phoneme overrides
   on the note, or a user dictionary for the DIFFS RU phonemizer. The syllable sidecar currently drops them.
5. **Piano latency:** subtract about 27 ms from the piano stem when mixing; it is constant.

## Next steps

- Kirill listens to `audio/preview_mix.wav`, and to `audio/vocal_xml_shared.wav` against
  `audio/vocal_xml_flat.wav`, to judge whether the eighth-level rubato sounds natural.
- Plan item 3 (one-verse symbolic spike): a full 16–24-bar verse through this chain, then fixed RVC, then
  `ab_eval.py`, gated clicks and Whisper WER on the dry CHiAKi vocal. The harness and scripts here are reusable;
  add stress overrides first.
- Optional: send the OpenUtau MusicXML tempo limitation and the `(int)alter` truncation upstream.

## Files

Everything is in `exp_output/song_spec/symbolic_spike/`.

**Scripts** (`scripts/`, all kept):
- `reproduce.sh`
- `make_score.py`
- `perform_piano.py`
- `probe_pt_tempo.py` (the tempo-following probe)
- `shared_tempo.py`
- `measure.py`
- `ou_headless/{OuHeadless.csproj,Program.cs}` (the headless OpenUtau harness)

**Project data** (`project/`, kept in git):
- `verse.musicxml`, `verse_alter.musicxml`, `verse_bar_tempo.musicxml`
- `staged_ru_S1.musicxml`: the whole song, from the first exporter run
- `piano_score.mid`, `piano_perf.mid`, `piano_mapped.mid`, `piano_shared.mid`, `vocal_shared.mid`
- `verse_score.json`, `validation.json`, `tempo_map.json`, `shared_tempo.json`, `perform_log.json`,
  `probe_pt_tempo.json`, `measure.json`
- Logs: `sfizz_render.log`, `reproduce_run.log`, `measure_rerun.log`
- `openutau/`: `.import.json`, `.phonemes.json`, `.ustx` and `.log` for every harness run, plus
  `fullsong_smoke.*` (the first import-only smoke test of the whole 16-bar song)

**Audio** (`audio/`, git-ignored with `*.wav *.flac *.mp3`):
- `piano.wav`
- `vocal_xml_shared.wav`, `vocal_midi_shared.wav`, `vocal_xml_flat.wav`, `vocal_xml_bartempo.wav`,
  `vocal_xml_shared_tuning50.wav`
- `preview_mix.wav`

**Sources** (`docs/research/sources/2026-12-20-symbolic-spike/`): cards and `fetch-log.jsonl` are committed;
`raw/` and `text/` are git-ignored. They cover:
- the Pianist Transformer HF card;
- CHiAKi v1.8.1 `SHA256SUMS`;
- the Salamander LICENSE;
- the Salamander releases API, which returned an empty list.

The CHiAKi model card was not fetched again: it is already saved in `2026-12-20-conditioned-vocal/web`. Other
documents were read from the existing local archives or from the installed checkouts and voicebank
(`terms.txt`).

**Progress log:** `progress.md`.
