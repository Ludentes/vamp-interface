# Symbolic music models, score consumers and the representation question (2026-12-20)

Tags: [web] means a saved page or paper, [code] means a cloned repo I read, [inference] means my own reasoning. Raw copies of every page are under `docs/research/sources/2026-12-20-symbolic-music/web/` (raw/, text/, cards/, fetch-log.jsonl). Repo stars and last-push dates come from the GitHub API today (`gh/repo-stats-1.tsv`, `gh/repo-search.tsv`). Where earlier archives from today already covered a source (YuE2, OpenUtau, DiffSinger, SoulX, MuLaCover, NotaGen README), I reused them and did not fetch again.

## Headline findings

- **No open model writes a lead sheet with lyrics on its notes for Russian.** The models that place syllables on notes are SongComposer (EN/ZH) and the 2026 work that builds on it. YuE2's ABC planner writes melody and chords, but its own skill docs say the model takes "lyrics and ABC, not a forced phoneme-to-note alignment channel". Its ABC helper rejects `w:` lyric lines, and the docs say to keep the syllable-to-note mapping in a sidecar ([code] `YuE/skills/yue2-music/references/abc-editing.md:80,122-126`). So for EN+RU, the song spec's lyric layer has to come from a person, or from an LLM checked by a validator.
- **Infilling exists and works on MIDI, but only for pop and multitrack corpora.** The options are the Anticipatory Music Transformer (accompaniment from a melody given as controls, Apache-2.0), MIDI-LLM (AMT tokens on Llama-3.2-1B), MIDI-RWKV and Moonbeam's infill branch. None is trained for nocturne piano writing.
- **Pianist Transformer turns its rubato into an editable tempo map, which closes the vocal-sync gap.** It is Apache-2.0, has 135M parameters and runs on CPU. Its `map_midi` keeps the notes in score ticks and writes the expressive timing as a per-onset tempo map ([code] `PianistTransformer/src/model/generate.py:130-200`). That tempo map can become the song spec's tempo map, and the vocal then follows the same rubato. VirtuosoNet won the live RenCon 2025 round (3.62/5 against 4.40 for the human), but it outputs performance MIDI in absolute time [web].
- **Neural piano renderers sound better than sampled pianos but lose timing.** PianoPoet (Sony, 2026-12) scores 4.15/5 for naturalness, against 4.55 for real recordings. Transcribed back, its onsets score F1 70.5, against 98.7 for FluidSynth, and its weights are CC BY-NC-SA [web]. Timing precision is exactly what our vocal lock needs, so sfizz + Salamander stays.
- **Mel stays inside the synthesizer.** Every control we want (lyrics, phoneme timing, microtonal pitch, vibrato, breath, tension) is already explicit one level above mel, in DiffSinger's input: `note_seq` is parsed with `round_midi=False`, so fractional MIDI pitch works, plus an `f0_seq` curve and the variance curves ([code]). Mel-inpainting papers repair *recorded* singing, which we never have.

## Symbolic generators

| Model | Conditions on | Output | Lead sheet + lyrics? | Infill? | Quality evidence | Licence code / weights | Maintenance | VRAM |
|---|---|---|---|---|---|---|---|---|
| **YuE2 ABC planner** (`YuE2GenerateABC`) | lyrics, style text; generates ABC, then audio. Also accepts an edited `--abc-file` | ABC with Vocal + Ins voices and chord symbols | Melody + chords yes; lyric-to-note alignment **no** (sidecar) [code] | No native infill. Edits are made by an external LLM agent on the ABC, then re-rendered [code `docs/editing.md`] | YuE2 tech report (WildSongBench) [code] | Apache-2.0 / **CC BY-NC 4.0** plus a creator permission; companies need a licence [code README:273-285] | Active (pushed 2026-11) | 24 GB recommended; a low-VRAM mode ran on an 8 GB laptop [code `docs/hardware.md`] |
| **NotaGen / NotaGen-X** | a "Period-Composer-Instrumentation" prompt only (e.g. Romantic-Chopin-Keyboard) | ABC (interleaved, bar-patched) → MusicXML | Piano and orchestral sheets; no lyrics | Prefix continuation only. The prompt goes in as metadata lines (`patchilize_metadata(prompt_lines)`), so forcing `K:`/`M:`/`Q:` header lines is plausible but untested [code `inference/inference.py:137-156`, inference] | IJCAI-25: A/B tests with 92 music-college participants; beat MuPT and MET on CLaMP-2 score [web](https://ijcai.org/proceedings/2025/1134.pdf) | MIT / MIT [web HF] | 1,256★, **last push 2025-04** (stalled) | about 8 GB for NotaGen-X [web] |
| **Anticipatory Music Transformer** | MIDI prefix plus *controls* (e.g. a melody); generates the accompaniment around them | MIDI events (arrival-time tokens) | Melody→accompaniment yes; no lyrics | **Yes**, the main feature: `generate(..., inputs=history, controls=melody)` [code README] | Paper human eval vs. Lakh baselines [web](https://arxiv.org/abs/2306.08620) | Apache-2.0 / Apache-2.0 (stanford-crfm/music-*) [web] | 210★, last push 2026-07, code 2024 (quiet) | small/medium/large ≤ ~800M; fits easily [inference] |
| **MIDI-LLM** (ISMIR 2026) | free text (genre, mood, key, tempo, chords) plus infill spans | AMT MIDI tokens | Fine-tuned on TheoryTab lead sheets (melody + chord + click) in the paper. I did not confirm that this fine-tune is released [web, inference] | **Yes** (AMT augmentation in training) [web] | Beats Text2midi: FAD 0.173 vs 0.818, CLAP 0.221 vs 0.187, 7–13× faster [web](https://arxiv.org/abs/2511.03942) | Code licence not stated (LICENSE 404); weights under the **Llama 3.2 licence** [web] | 159★, push 2026-07 | "16 GB+" recommended; fp8 via vLLM [web] |
| **MIDI-RWKV** | multitrack context plus attribute controls; state-tuning on a few examples | MIDI | No | **Yes** (bar infilling); beats MIDI-GPT and MIDI-Mistral by the authors' own metrics [web](https://arxiv.org/abs/2506.13001) | GigaMIDI test set | MIT | `christianazinn/MIDI-RWKV`, 27★, last push 2026-01 (small) | ~35M parameters, CPU [web] |
| **Moonbeam** | MIDI; a conditional/infill branch (`conditional_gen_commu`) with chords | MIDI | No | On a branch; the conditional checkpoint links are still "TODO" [code README] | Paper | Apache-2.0 | 91★, last push 2025-06 (small, stalling) | not stated |
| **Aria** (EleutherAI, ISMIR 2025) | a piano MIDI prompt (continuation) | Expressive performance MIDI | Piano only | Continuation only [code README] | Trained on about 60k h of transcribed piano. The README warns it **may memorise Chopin**, a real risk for our style target [code] | Apache-2.0 / Apache-2.0; the Aria-MIDI dataset is CC-BY-NC-SA [web] | 128★, push 2026-05 | LLaMA-3.2-1B-sized; a few GB [inference] |
| **Text2midi** (AAAI 2025) | text caption (key, tempo, chords as words) | REMI MIDI | No | No | Own listening test: chord matching 2.50/7, key matching 3.64/7 (weak at harmonic control) [web README] | MIT / Apache-2.0 | 187★, last push 2025-02 (stalled) | ~0.3B |
| **MuseCoco** (Microsoft muzic) | text → attributes (key, tempo, metre, instruments, emotion) → music | REMI-like MIDI | No | No | Below Text2midi in the Text2midi study [web] | MIT | **muzic is archived** | — |
| **SymphonyNet** | MIDI prime plus optional chord constraint | multitrack MIDI | No | No | 2022 | MIT | **dead (2022)** | — |
| **ChatMusician** | chat text | ABC | Folk-tune ABC; no lyric alignment | No | MusicTheoryBench [web] | tag MIT, but LLaMA-2-7B derived [inference] | **dead (2024-04)** | ~15 GB fp16 [inference] |
| **MuPT** (ICLR 2025) | ABC prefix (multi-track synchronised ABC) | ABC | No | No | Lost to NotaGen in NotaGen's tests [web] | Apache-2.0 weights on HF | official repo 4★, last push 2024-05 (**dead**). `MuPT-hub/mupt` is an unrelated polymer toolkit | 1.97B |
| **Mustango** | text plus chords/beats/tempo/key | **audio** (diffusion), not symbolic | — | — | — | MIT | last push 2025-06 | — |
| **SongComposer** (ACL 2025) | lyrics ↔ melody (tuples of word, note, duration) | symbolic melody plus lyric tuples | **Yes, lyric-aligned melody**, EN/ZH only [web] | No | Paper ablation: word-level alignment is best | Apache-2.0 code (InternLM2-7B base) | 252★, last push 2025-05 | ~16 GB [inference] |
| Lyric-to-melody with rule constraints (2026-04) | lyrics, rule-based alignment/DPO | syllable / pitch / duration tuples | Yes, ZH | No | own | no code found | — | — |
| **Diffugue** (2026-11) | masked ABC canvas (discrete diffusion, any-order) | ABC | No | **Yes**, by design (mask any measure or voice) [web](https://arxiv.org/abs/2612.06339) | own | `naivecynics/Diffugue`, 2★ (tiny) | — | — |
| **Frontier LLMs writing ABC / MusicXML / grammar** | anything in the prompt | text score | Yes in principle: ABC `w:` and MusicXML `<lyric syllabic>` are standard [web] | Yes: regenerating bars 9–12 is an ordinary text edit | Libretto (2026-06) ran Claude Code with Opus 4.8 as composer. Education drills passed 6/8 with Opus, 3/8 with Sonnet, 3/8 with Haiku; gap-fill pass rate rose from 12% to 39% with a measure-and-regenerate loop of up to 3 rounds [web](https://arxiv.org/abs/2606.22708). A Bengali study rated Gemini 2.5 Pro best of 33 models but found weak stylistic control [web](https://arxiv.org/abs/2606.05522). I found no head-to-head on ABC *composition* quality that includes Claude | — | Libretto: Python, `anthropic` as the default generator [code README] | API |

Two observations:

- The only open models that condition on *a melody to harmonise* or *an infill region* are AMT-family models trained on Lakh/GigaMIDI pop multitrack [web]. For a nocturne left hand under a given melody and chord track, a deterministic voicing/arpeggiation from the chord track (music21) is the controllable baseline. AMT is the "variation" generator next to it [inference].
- NotaGen-X is the only model trained specifically on romantic piano sheets. It cannot take our melody or chords, so it can only *suggest* textures to borrow [code/inference].

## Downstream: what consumes MIDI or a score

### Renderers

- **sfizz** (BSD-2, 535★, pushed 2026-12-20).
  - `sfizz_render` takes `--sfz --midi --wav`, `--channel-sfz CH=FILE`, `--float` and `--use-eot` [code `clients/sfizz_render.cpp:99-115`].
  - Scala microtuning exists in the library (`sfizz_load_scala_file`, root key) but is **not exposed on the render CLI** [code `src/sfizz.h:227-285`]. A 10-line wrapper or a per-region SFZ `tune` (cents) would be needed [web sfzformat].
- **FluidSynth** (LGPL-2.1, 2,591★, active).
- **Pianoteq**: commercial physical modelling [web]. Caution: the GitHub repos named "pianoteq-…" with ~390★ are crack spam.
- **Neural MIDI→audio:**
  - **PianoPoet**: 4.15/5 naturalness, but onset F1 70.5 and CC BY-NC-SA weights [web](https://arxiv.org/abs/2612.11981), [HF](https://huggingface.co/loubb/pianopoet).
  - **P-MUSE**: instrumental, 481M parameters, timbre prompt; onset F1 90.8, subjective 2.39 [web](https://arxiv.org/abs/2608.01920).
  - **MIDI-VALLE**: subjective 2.59 [web].
  - In that benchmark FluidSynth used the cheap FluidR3 GM soundfont (subjective 1.73), not Salamander, so the gap to a good sampled piano is unmeasured [web, inference].
  - **neuralpiano**: deprecated 2026-12-16 and needed 40 GB VRAM. Its successor **PianoEAR** is announced with no weights yet [web].
  - **MIDI-DDSP** and Magenta's **music-spectrogram-diffusion** are archived [gh].

### Expressive performance (flat score → human-like performance)

- **Pianist Transformer** (ICML 2026, Apache-2.0, 135M, CPU inference).
  - Trained with self-supervision on more than 100k h of MIDI, then fine-tuned.
  - Claims to be "statistically indistinguishable" from human pianists in its own blind test.
  - Has Expressive Tempo Mapping to DAW-friendly MIDI [web/code](https://github.com/yhj137/PianistTransformer).
  - It did not enter RenCon.
  - `map_midi` asserts a single instrument [code].
- **VirtuosoNet** (Apache-2.0, 132★, pushed 2026-12).
  - Reads **MusicXML**, takes `--composer Chopin` (16 composers) and `--boolPedal` [code README].
  - Won the live round of RenCon 2025 at 3.62/5 (human 4.40). The rule-based Director Musices won the preliminary round at 4.33/5 [web](https://arxiv.org/abs/2605.02059).
- **midihum**: velocity only, XGBoost, GPL-3.0; 3rd at RenCon [web].
- **ScorePerformer**: text-direction control, but CC BY-NC-SA [web].
- **piano-performer-cfm**: flow matching, MIT, trained on 1,377 pairs, small [web].

### Singing synthesisers that read a score

- **OpenUtau's MusicXML import** reads `<lyric>` with `syllabic` merging, `<sound tempo>` changes and pitch `alter`. It **casts `alter` to int** (`(int)note.Pitch.Alter`, `MusicXML.cs:153`), so quarter-tones in MusicXML are silently dropped [code]. MIDI import reads the tempo map and lyric meta events with encoding detection (`MidiWriter.cs:45-67`) [code].
- **DiffSinger**: `note_seq` takes fractional pitch, plus `f0_seq` and the variance curves [code `inference/ds_variance.py:120`].
- **NNSVS**: MusicXML → HTS labels, MIT, last push 2023 (dormant) [web/gh].
- **Sinsy**: MusicXML; its DNN voices are not open [web](https://arxiv.org/abs/2210.15987).
- SoulX-Singer and Vevo2 are covered in the conditioned-vocal report.

### Score-conditioned audio generation

- **YuE2** renders audio from a given (edited) ABC [code].
- **MuLaCover** takes melody, chord and drum MIDI; weights are non-commercial [prior report].
- **ACE-Step cover** takes *audio* codes, not MIDI, so MIDI would be rendered first [prior report].
- Music ControlNet (melody, dynamics, rhythm) is a paper; I did not find weights.

### Tools

| Tool | Licence | Stars | Use |
|---|---|---|---|
| music21 | BSD-3 | 2,657, active | parse, validate and convert ABC/MusicXML/MIDI; has `Pitch.microtone` [web] |
| MuseScore CLI | — | — | `-o/--export-to` file conversion and PDF [web] |
| abc2midi (abcMIDI) | — | — | ABC → MIDI; ChatMusician uses it [web] |
| partitura | Apache-2.0 | 387 | score/performance alignment and I/O |
| MidiTok | MIT | 913 | tokenizers |
| symusic | MIT | 192 | fast MIDI I/O |

## The representation question

| Level | Controls exactly | Loses | Microtonal | Evidence |
|---|---|---|---|---|
| **Symbolic (MIDI 1.0 / MusicXML / ABC)** | pitch, onset, duration, velocity, pedal (CC64), tempo map, metre, key, chord symbols, lyric syllables per note | timbre, phonation, vibrato shape, formants, breath | MusicXML `alter` takes decimals (0.5 = quarter-tone sharp) [web W3C]. MIDI 1.0 needs per-channel pitch bend. The ABC 2.1 standard has only ^ = _ accidentals [web] | all generators above |
| **Intermediate expressive layer** (MIDI 2.0 / MPE; DiffSinger `.ds` and OpenUtau curves) | per-note 32-bit pitch and per-note controllers (MIDI 2.0); per-note channel bend ±48 st (MPE). For voice: phoneme durations, fractional `note_seq`, `f0_seq`, energy, breathiness, voicing, tension | still no timbre (the voicebank supplies it) | **Native**: continuous f0 in Hz and fractional notes [code]; OpenUtau `PITD` in cents | [web midi.org](https://midi.org/the-state-of-midi-2-0-high-resolution-performance-and-the-rise-of-profiles-update-feb-2026), [web SOS MPE], DiffSinger code |
| **Audio-codec / latent tokens** | whatever the conditioning exposes: text, lyrics, style, reference timbre, region repaint | exact pitch and timing. ACE-Step's planner runs at 5 Hz FSQ codes and its VAE latent at 25 Hz [prior report]; YuE2 uses 25 Hz semantic codes [code]. Tempo and metre are soft constraints | only what the model hallucinates | ACE-Step and YuE2 reports; tutorial [web](https://arxiv.org/abs/2610.38252) |
| **Mel + vocoder** | the spectrogram itself. DiffSinger: 128-bin mel at hop 512 / 44.1 kHz into an NSF-HiFiGAN driven by f0 [code `acoustic_exporter.py:132`] | phase (the vocoder rebuilds it). Editing mel directly breaks the f0/mel consistency the NSF vocoder expects [inference] | f0 is already explicit at the vocoder input | SRF-SVB masked-mel inpainting fixes the pitch and rhythm of *amateur recordings* [web](https://arxiv.org/abs/2609.25610). SingFlex inpaints lyrics via HuBERT features [web](https://arxiv.org/abs/2407.09346). DiffSinger has `vocode.py` to vocode a given mel [code] |

**Verdict: keep mel inside the synthesizer.**

- Every parameter on Kirill's list exists above mel as an explicit input:
  - voice → voicebank or RVC model;
  - timbre → CLR sub-banks or RVC index;
  - base note → `SHFT` or RVC `pitch`;
  - microtones → fractional `note_seq`, `f0_seq` or `PITD`;
  - expression → the variance curves.

  [code]
- RVC also consumes f0 plus content features and re-synthesises through NSF-HiFiGAN. It does not take mel [prior RVC report]. **The f0 curve is the common currency for pitch, including microtones**, across SVS → RVC.
- Mel-domain editing models solve a problem we do not have, repairing a fixed recording. Our takes are deterministic re-renders from the spec, so re-rendering is cheaper and exact [inference].
- None of the mel editors shows Russian training or released weights I could find [web, inference].
- Codec-level generation (ACE-Step, YuE2) is where the scatter-gather pipeline came from: no hard tempo or pitch. Keep it as the fallback backing source only.

**Microtonal path** [code/inference]:

- **Spec:** MusicXML with decimal `alter`, or a sidecar of cent offsets.
- **Vocal:** do not rely on OpenUtau's MusicXML import, because it truncates `alter`. Write cents into `PITD`, or generate DiffSinger `.ds` with fractional notes directly.
- **Piano:** either a Scala file through the sfizz API, or channel-per-note pitch bend (MPE style), or per-region SFZ `tune`. All three need a small wrapper, because `sfizz_render` has no Scala flag.

## Recommendation per stage

| Stage | Top | Fallback | Why |
|---|---|---|---|
| Melody + chords + lyrics (song spec) | Claude writes MusicXML/ABC with `w:` syllables; music21 validates range, key, syllable count and stress marks; up to 3 measure-and-regenerate rounds (the Libretto pattern) | `YuE2GenerateABC` for melody + chords, with lyrics aligned in a sidecar; or hand-written in MuseScore | Only an LLM or a person can place EN+RU syllables on notes. YuE2 has no `w:` channel [code] |
| Accompaniment texture under the melody | Deterministic Chopin-style left-hand voicing from the chord track (music21) | AMT: the melody as `controls`, infill per section (Apache) | AMT is the only open melody-conditioned infiller; Lakh-trained [web/code] |
| Bar-level regeneration (e.g. bars 9–12) | LLM text edit of those bars plus validator | AMT / MIDI-LLM infill on the MIDI | — |
| Performance (rubato, velocity, pedal) | **Pianist Transformer** → `map_midi` tempo map becomes the spec tempo map, shared with the vocal | VirtuosoNet `--composer Chopin` from MusicXML (needs alignment back to score time); midihum for velocity only | the tempo map comes back in score ticks [code] |
| Piano audio | sfizz + Salamander | Pianoteq (commercial); PianoPoet only as an NC quality reference | onset precision [web] |
| Guide vocal | OpenUtau + DiffSinger CHiAKi (MIDI or MusicXML import; microtones via `PITD`) | SoulX-Singer score mode (EN) | prior report plus [code] |
| Representation | symbolic spine plus the DiffSinger/OpenUtau curve layer; f0 carries pitch through RVC | — | mel editing not justified |

**Cheapest spike: about 1 hour, CPU only, no GPU.**

1. Claude drafts 8 bars of an RU verse as MusicXML with `<lyric syllabic>`.
2. `music21` validates it (round-trip, syllable count).
3. Pianist Transformer renders the piano part and `map_midi` produces the rubato tempo map.
4. Write that tempo map into the vocal MusicXML and import it into OpenUtau.
5. Check three things:
   - Cyrillic syllables land on the right notes;
   - the tempo changes are honoured;
   - vocal and piano onsets agree after both render (sfizz for the piano).

This tests both new claims (lyric import and the shared rubato map) before any model choice is made. A second, 30-minute check: put one `alter=0.5` note through the import and confirm it is truncated, which motivates the `PITD` route.

## Caveats

- MIDI-LLM's code licence is unknown (LICENSE file 404), and I could not confirm that its lead-sheet fine-tune is released.
- PianoPoet's GitHub (`sony/pianopoet-open`) returns 404 through the API, so it may be private. The HF weights are public.
- The ComposerFlow openreview PDF returned 403.
- The Pianist Transformer "indistinguishable from human" claim comes from its own test only.
- I ran nothing on a GPU.

## Written to disk

All under `/home/newub/w/vamp-interface/docs/research/sources/2026-12-20-symbolic-music/`:

- `progress.md`: milestone log.
- `web/`: 88 fetches via `save_source.py`, each with `raw/`, `text/` and `cards/`, plus `fetch-log.jsonl`. 85 succeeded and 3 failed, all logged: `midi-llm-license` 404, `pianopoet-open-readme` 404, `composerflow-openreview` 403.
  - Papers: Diffugue, Libretto, BACH, MIDI-RWKV, MIDI-LLM, Pianist Transformer, PianoPoet, P-MUSE, LilyPond bench, NLP4MusA ABC, Break-the-Beat, lyric2melody-rules, SongComposer, MusiChat, Aria scaling, Aria-MIDI, South-Asian LLM music, MuSP-Bench, TOMI, AMT, NNSVS, SRF-SVB, SingFlex, DiffSinger, RenCon 2025, RenderBox, Music ControlNet, NotaGen IJCAI, ChatMusician, MuseCoco, Moonbeam, MuPT, the music-audio generation tutorial, LaDA-Band.
  - READMEs: Aria, MIDI-LLM, anticipation, Text2midi, Moonbeam, ChatMusician, MuPT-hub, muzic, MuseCoco, SymphonyNet, Mustango, PianistTransformer, ScorePerformer, VirtuosoNet (+ LICENSE), PianoEAR, neuralpiano, Libretto, MIDI-DDSP, midihum, MidiTok, partitura, FluidSynth, NNSVS, aria-midi.
  - HF cards: aria-medium, NotaGen (ElectricOnes), NotaGenX-Quantized, MIDI-LLM-1B, AMT music-medium-800k, text2midi, Moonbeam, ChatMusician, MuPT-1.97B, VirtuosoNet, Pianist Transformer, piano-performer-cfm, PianoPoet.
  - Project and spec pages: SongComposer, P-MUSE, PianoPoet demo, MIDI 2.0 state (Feb 2026), Sound On Sound MPE, MusicXML `alter` and `lyric`, ABC standard 2.1, music21 pitch, SFZ `tune`, MuseScore CLI, abcMIDI, Pianoteq.
- `gh/repo-stats-1.tsv` and `gh/repo-search.tsv`: stars, last push, licence and archived flag.
- `repos/` (shallow clones, SHAs in `repos/SHAS.txt`): NotaGen 4553cd7, anticipation af37397, MIDI-LLM 93c660c, aria c2f67bc, PianistTransformer 747df2d, virtuosoNet b23903f, sfizz 8f58bd9, Moonbeam 4e2c015.

The report itself was not written to a file, because this agent cannot write report files. Please save this handback as `sources/2026-12-20-symbolic-music/report.md`. No scratch scripts were written; I made no edits outside the archive directory.