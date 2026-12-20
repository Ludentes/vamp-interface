---
status: live
topic: music-generation
supersedes: 2026-12-20-music-studio-pipeline-design
---

# Studio-style song pipeline, v2: the song spec, per-stage choices, theory layer

v1 (`2026-12-20-music-studio-pipeline-design.md`) replaced the scatter-gather pipeline with a studio-style one. v1
stays as written. This v2 folds in everything learned since:

- Kirill's further steers. Pick the best model per stage. Parameterize each stage (voice, timbre, base note, …).
  Research which models write MIDI and what consumes it. Decide whether to work at MIDI or mel level or "dive deeper".
  Bring in Wyschnegradsky, mathematical music theory and general music theory.
- Two more research reports, on symbolic music and on music theory.
- The first RVC A/B round (`2026-12-20-rvc-ab-round-1.md`).

Sources behind every claim, each with a report plus a saved source archive:

| Report | Archive | Covers |
|---|---|---|
| `report-ace-step.md` | `sources/2026-12-20-music-pipeline-arch/` | ACE-Step 1.5 code vs paper; lego, repaint, timbre; lyric skipping; parameter surface |
| `report-rvc.md` | same | RVC as vendored in TTS-Audio-Suite vs upstream and component papers; four bugs |
| `report-separation.md` | same | Mel/BS-RoFormer, kijai node, audio-separator; chain review |
| `report.md` | `sources/2026-12-20-conditioned-vocal/` | conditioned vocal recording, score-driven singing, backing; per-stage parameter tables |
| `report.md` | `sources/2026-12-20-symbolic-music/` | symbolic generators, MIDI consumers, MIDI vs mel |
| `report.md` | `sources/2026-12-20-music-theory/` | Wyschnegradsky, mathematical and general theory as computable checks |

Claims tagged in those reports as [web], [code] or [inference] keep that status here. I verified these myself:

- the four RVC bugs, against the code;
- the A/B numbers, which I measured.

## Why the pipeline changed

**Old:** ACE-Step renders a finished mix → MelBand separates it → RVC re-voices the vocal → remix → repair.

Every hop damages the audio:

- separation leaves bleed and reverb in the vocal;
- RVC adds artifacts;
- the remix needs DSP repair.

A/B round 1 confirmed that repairing upstream barely helps:

- cleaning the vocal was neutral for EN and harmful for RU;
- no RVC setting clearly beat the others;
- the bug fixes changed the timbre measurably, but whether for the better awaits listening.

**New:** copy what professionals do. Someone writes a chart. The backing is recorded first. A singer records a
separate, dry track, guided by the backing, a guide melody, the lyrics and a click. Engineers mix the stems. Nothing
is ever pulled back out of a finished mix.

## Decision record: work at the symbolic level and keep mel inside the synthesizer

The question was which level to generate and edit at:

- symbolic (MIDI, MusicXML, ABC);
- an intermediate expressive layer (MIDI 2.0/MPE, DiffSinger/OpenUtau curves);
- audio-codec tokens (ACE-Step, YuE2);
- mel spectrogram plus vocoder.

**Decision.** The song spec is symbolic (MusicXML or MIDI plus a JSON sidecar). Expression lives in the intermediate
curve layer. Mel is touched only inside the singing synthesizer and RVC.

**Why:**

- **Every control on Kirill's list already exists above mel as an explicit input** [code]:
  - Voice comes from the voicebank or RVC model, and timbre from CLR sub-banks or the RVC index.
  - Base note is `SHFT` or RVC `pitch`. Microtones are fractional `note_seq`, `f0_seq` or OpenUtau `tuning`/`PITD`.
  - Vibrato, breath, tension and energy are explicit DiffSinger curves.
- **The f0 curve is the common currency for pitch.** It runs from the score through DiffSinger to RVC, microtones
  included. RVC takes f0 plus content features; it never takes mel.
- **Mel-domain editors repair fixed recordings.** SRF-SVB masked-mel inpainting and SingFlex lyric inpainting both do
  this [web]. Our takes are deterministic re-renders from the spec, so re-rendering is exact and cheaper.
  - Editing mel directly also breaks the f0/mel consistency that the NSF vocoder expects [inference].
  - We found no mel editor with Russian training or released weights [web].
- **Codec-token generators give no hard pitch, tempo or metre.** That covers ACE-Step's 5 Hz FSQ codes and 25 Hz VAE
  latents, and YuE2's 25 Hz semantic codes [code/web]. This is where the scatter-gather came from. They stay as
  fallbacks for the backing and as a demo source.

**What it costs.** The musicality of the result now depends on the quality of the score. A flat MIDI renders as a flat
performance. The design handles this with an expressive-performance stage, a spec ranker and human editing.

## The song spec

One file set per song is the single source of truth. Every stage reads it, and every stage's output is checked
against it.

**`song.musicxml`** (or `song.mid` plus `song.lyrics.json`):

- **Header:** title, key and mode, metre, form labels (A, A′, B, A″, coda) as rehearsal marks.
- **Tempo map:** the base tempo, plus the expressive tempo track once the performance stage has run.
- **Parts:**
  - **Vocal:** the melody, with exactly one lyric syllable per note (`<lyric syllabic>` in MusicXML).
  - **Piano right hand:** may double or decorate the melody.
  - **Piano left hand:** generated from the chord track by the auto-voicer, or hand-written.
  - **Chord track:** harmony symbols, or Roman numerals in a sidecar.
- **Dynamics and pedal:** hairpins and pedal marks in MusicXML; velocities and CC64 after the performance stage.
- **Microtonal branch:** decimal `alter` (0.5 = quarter-tone sharp), or cent offsets in the sidecar, because
  OpenUtau's MusicXML import truncates `alter` to an integer [code `MusicXML.cs:153`].

**`song.spec.json` sidecar** holds what notation does not carry well:

| Section | Fields |
|---|---|
| `song` | language (`en`/`ru`), style tags, target duration, seed family, licence notes |
| `voice` | engine (`diffsinger:chiaki`, `soulx`, `ace-lego`), voice id, range (lowest/highest MIDI note), transposition (semitones), gender (−100…100), breathiness, tension, vibrato defaults (depth cents, period ms, onset %), energy per section |
| `swap` | RVC model and index, transpose, index_rate, protect, rms_mix, f0 method, `RVC_FIXES` on/off; or a SoulX-SVC prompt clip |
| `lyrics` | per-syllable stress (from ruaccent / CMUdict, human-confirmed), phoneme overrides for OpenUtau (stressed-vowel phonemes for DIFFS RU) |
| `performance` | renderer (`pianist-transformer`, `rule`), tempo-map smoothing (beat level), vocal rubato tolerance (ms) |
| `mix` | vocal level vs backing (dB), reverb type and amount, loudness target (−14 LUFS), true-peak ceiling (−1 dBTP) |
| `tuning` | `12edo` (default), or a Scala file / cents grid for the microtonal branch |
| `provenance` | for each value: `explicit` (a person set it), `derived` (computed, with the rule named), or `prompt` (a text tag that can't be enforced) |

The provenance field records whether each parameter is enforceable or only hoped for, which Kirill asked for when
parameterization came up.

## Stages: top choice and fallback

| Studio step | Stage | Top choice | Fallback | Evidence |
|---|---|---|---|---|
| Chart | Draft the spec (melody, chords, lyrics on notes) | **Claude writes MusicXML/ABC with syllables.** The spec validator gates it. Up to 3 measure-and-regenerate rounds (the Libretto pattern); best-of-N with the spec ranker | `YuE2GenerateABC` (native ComfyUI) for melody and chords, with lyrics aligned in the sidecar. YuE2 has no lyric-to-note channel and rejects `w:` lines [code]. Or hand-written in MuseScore | Only an LLM or a person can put EN/RU syllables on notes. SongComposer does lyric-aligned melody for EN/ZH only. Libretto: Opus passed 6/8 drills; gap-fill rose from 12% to 39% with the regenerate loop [web]. MusicRLVR: a 70B LLM met only 0.044 of four-constraint requests, so a validator gate is mandatory [web] |
| Arrangement | Left-hand texture under the melody | **Deterministic auto-voicer:** Chopin-style broken chords from the chord track, choosing voicings that minimise voice-leading distance (Tymoczko), with outer-voice parallel checks | Anticipatory Music Transformer (Apache-2.0): the melody as `controls`, infilling per section. NotaGen-X (MIT) as texture inspiration only, since it has no key, chord or tempo control | AMT is the only open infiller conditioned on a melody, and it is pop/Lakh-trained [web/code] |
| Bar-level edits | Regenerate bars 9–12 | Text edit of those bars by an LLM, then re-validate | AMT / MIDI-LLM infilling on MIDI. MIDI-LLM's code licence is unknown, and its lead-sheet fine-tune is unconfirmed | — |
| Performance | Rubato, velocity, pedal | **Pianist Transformer** (ICML 2026, Apache-2.0, 135M parameters, runs on CPU). `map_midi` keeps notes in score ticks and writes timing as a tempo track [code]. **That tempo track becomes the spec's tempo map, so the singer follows the same rubato** | VirtuosoNet (Apache-2.0) `--composer Chopin` from MusicXML; it won the RenCon 2025 live round at 3.62/5 against 4.40 for a human, but outputs absolute time and needs alignment back. Or a rule-based phrase arch plus final ritardando | Pianist Transformer claims to be "indistinguishable" from humans in its own test only [web] |
| Backing recorded first | Piano audio | **sfizz + Salamander Grand V3** (BSD-2 / CC-BY 3.0). Exact onsets and no learned artifacts | Pianoteq (commercial, physical model, Scala/MTS-ESP). ACE-Step instrumental pass (fixed tempo only) | PianoPoet (neural) sounds more natural (4.15/5) but its transcribed onsets reach F1 70.5 against 98.7 for FluidSynth, and its weights are CC BY-NC-SA. Timing is what the vocal lock needs [web] |
| Guide vocal | Dry vocal from the score | **OpenUtau + DiffSinger, voice CHiAKi** (v1.8.1; RU+EN; commercial use and RVC conversion explicitly allowed; weight extraction forbidden). Every expressive control is explicit (table below). Imports the MIDI tempo map and lyrics | EN only: SoulX-Singer score mode (Apache-2.0, ComfyUI node). As a lottery, an hour at most: ACE-Step lego `vocals` (base models only; the expected `is_lego_sft` checkpoint is unreleased; users report about 1 usable take in 10) | — |
| Session singer | Voice swap on a clean, dry input | **RVC** with `RVC_FIXES=1` (pending the listening test), transposed as the spec says | SoulX-Singer-SVC zero-shot (Apache-2.0). Seed-VC is archived and GPL-3.0 | A/B round 1 |
| Mix | Stems to master | `postprocess.py` chain without separation and repair: level, reverb send, bus compression, loudnorm | — | — |

Removed from the main path: MelBand / audio-separator separation, de-reverb, and the DSP repair of RVC output. They
stay available only for the fallback path, where ACE-Step renders a demo mix that we transcribe.

## Parameters per stage

E = explicit control, P = prompt/text only, N = not available. The full per-model tables are in the
conditioned-vocal and symbolic reports.

| Spec field | Piano (MIDI → sfizz) | ACE-Step 1.5 (fallback) | DiffSinger/OpenUtau CHiAKi | RVC |
|---|---|---|---|---|
| Key, metre | E | E (`keyscale`, `timesignature`) | E (from the score) | — |
| Tempo | E, full tempo map | E, single bpm; LM code budget fixed at `duration×5` | E, imports the MIDI tempo map | follows input |
| Chords, melody | E | N (cover codes only) | E notes | follows input f0 |
| Voice identity / timbre | — | one 2048-d timbre token; ComfyUI couples it to cover mode | voicebank, `CLR` sub-banks | E model + index, `index_rate` |
| Base note / transposition | E | P | E `SHFT` ±36 st, per-note `tuning` cents | E `pitch` semitones |
| Gender / age | — | P | E `GEN` −100…100 | via model choice |
| Vibrato | — | P | E per note: length 0–100 %, period 5–500 ms, depth 5–200 cents, in/out, drift | from input f0 |
| Breathiness, tension | — | P | E `BREC`, `TENC` −100…100 | — |
| Energy, dynamics | E velocity 1–127, CC64 pedal | P | E `DYN` −240…120, `VOIC` 0–100, `VOL` 0–200 | `rms_mix_rate` |
| Phoneme timing | — | N | predicted; editable per phoneme; `VEL` consonant velocity | follows input |
| Language, stress | — | E `language` (`ru` included) | E phonemizer (DIFFS RU, EN); stress via phoneme overrides | language-agnostic |
| Microtones | two channels, one bent a static +50 cents (sfizz default bend range is 200 cents), or Scala through the sfizz API | N | E per-note `tuning` cents → DiffSinger float `note_midi` | f0 is continuous; coarse bins are about 20 cents, so quarter-tones should survive [inference] |
| Quality knobs | sample set | steps, CFG, shift, LM temperature/top-p; DCW, APG, repaint are upstream only | render steps (acoustic 20, variance 40, pitch 10) | `RVC_FIXES` (F1–F6) |

## Checks against the spec

These replace sampling-time losses. They are deterministic and cheap. Ranked by value for cost (from the theory
report):

1. **Spec validator: a hard gate before any render** (about half a day). It checks that:
   - every vocal note has exactly one syllable;
   - the melody stays within `voice.range` and in key or scale (a cents grid in the microtonal branch);
   - a tempo map and metre are present;
   - chord tones sit on strong beats against the chord track;
   - phrase ends fall on lyric line ends.

   Built from music21 (BSD-3) and partitura (Apache-2.0). It is also the best-of-N filter for LLM, YuE2 or NotaGen
   drafts.
2. **Text-setting (prosody) checker plus stress injection, EN and RU** (about a day).
   - **Inputs:** lexical stress from ruaccent or silero-stress (both MIT, active) for RU and CMUdict for EN, plus the
     metric weight per note (GTTM grid / partitura `metrical_feature`).
   - **Scoring:** a stressed syllable should be on a strong beat, or longer or higher than its neighbours. Pauses
     should match line breaks.
   - **Outputs:** warnings, plus stress-resolved phoneme overrides for OpenUtau's DIFFS RU phonemizer, which has
     distinct stressed vowels (`aa`, `oo`, …) but does not resolve stress from context [code].
   - **Evidence:** ReLyMe; re-ranking alone lifted intelligibility from 2.94 to 3.32 [web].
   - **Calibration:** OpenScore Lieder (CC0, 1,352 voice + piano songs).
3. **Onset agreement after rendering.** Piano and vocal onsets are compared against the tempo map. The left hand gets
   a strict tolerance. The vocal gets a window, about ±80 ms (to be tuned), because Chopin's melodic rubato is local
   lead and lag over a steady accompaniment.
4. **Lyric coverage on the dry vocal.** Whisper / forced alignment (WhisperX with a Russian wav2vec2 model,
   ctc-forced-aligner MMS, MFA Russian v3.1.0). Every word sung, no extra words. Sung-vowel alignment quality is
   untested [inference].
5. **Intonation.** Vocal f0 (RMVPE) against score pitch, in cents: in key, in range, and microtonal targets hit.
6. **Master.** −14 LUFS, ≤ −1 dBTP (`analyze_audio.py`), and gated clicks (`gated_clicks.py`).
7. **Spec ranker** for best-of-N over drafts.
   - **Inputs:** validator pass, prosody score, MusPy `scale_consistency` and `pitch_class_entropy` within a band,
     and optionally an IDyOM information-content band.
   - **Not a training target:** don't train on this score. SMART reports that optimising against a reward model
     collapses diversity [web].

## The theory layer: what we use and what we skip

**Use:**
- **Tymoczko's voice-leading geometry.** Minimal taxicab distance between successive voicings serves as the
  auto-voicer's objective and as a smoothness metric.
- **music21 `voiceLeading` checks.** Parallel and hidden fifths/octaves, crossing, overlap: **outer voices only**
  (melody against bass), because chorale rules over-flag arpeggiated left hands.
- **Functional harmony.** Krumhansl key estimation and Roman numerals (music21, partitura). Each bar's notes are
  checked against its chord; cadences close phrases.
- **Neo-Riemannian transforms.** music21 L/P/R and chromatic mediants, as human-picked reharmonisation proposals at
  section boundaries. This is the Romantic idiom.
- **DFT of pitch-class sets.** The 5th coefficient gives diatonicity, and its phase the key region. A per-bar curve
  flags unwanted key drift. TIVlib (MIT, small) or a few lines of numpy.
- **Tension curves** (partitura, spiral array). A descriptive check that tension rises to a climax and falls; not a
  constraint.
- **GTTM metric weights.** Half of the prosody checker.
- **Chopin-nocturne idioms as generation rules:**
  - left-hand broken chords under a singing right hand, with heavy pedal;
  - harmonic vocabulary: secondary dominants, Neapolitan and augmented-sixth chords, diminished-seventh chains;
  - fioriture written as irregular runs;
  - rubato: global in the tempo map, melodic as local vocal offsets.

**Skip:**
- Mazzola's topos theory: no machine-usable payoff.
- Forte set classes: except for describing microtonal sets.
- Euclidean rhythms: little use in a nocturne.
- Tonnetz-embedding training: weak, single-source evidence.
- Training RL on theory rewards: re-ranking gets most of the gain.
- IDyOM: deferred, analysis only; it is Lisp and GPL-3.0.

## The microtonal branch (Wyschnegradsky)

**What his system offers a computer:**
- quarter-tone writing (24-EDO), plus third-, sixth- and twelfth-tones;
- the interval-naming table of the *Manual of Quarter-Tone Harmony*;
- scales built from interval cycles, including non-octave spaces.

His 13-tone quasi-diatonic scale computes exactly. Take thirteen members of the 11-quarter-tone cycle:
{0,1,3,5,7,9,11,12,14,16,18,20,22} quarter-tones. That gives eleven steps of 2 and two of 1, the two-step-size
analogue of the diatonic scale [computed]. Pansonority and the colour mandalas are philosophy and visualisation, not
algorithms.

**How each stage handles it with our renderers:**

| Stage | How | Cost |
|---|---|---|
| Spec | Quarter-tone MusicXML (decimal `alter`) or a cents sidecar. Scales are generated by rule from the cycle | in the validator |
| Piano | Wyschnegradsky's own method: two pianos a quarter-tone apart. That means two sfizz channels, the second with a static +2048 bend (+50 cents at the 200-cent default range), or a wrapper `.sfz` with `tune=50`. `sfizz_render` has no Scala flag, but `--channel-sfz` maps channels [code]. Avoid music21's per-note dynamic bends under the sustain pedal | about 2 h |
| Vocal | OpenUtau per-note `tuning` in cents → `AdjustedTone` → DiffSinger float `note_midi` [code `UNote.cs:28,39`, `DiffSingerUtils.cs:157-198`]. The pitch predictor was trained on 12-tone singing and may snap toward semitones, so a hand-drawn pitch curve is the fallback | 2–4 h |
| RVC | No change expected; measure f0 deviation from the score in cents | — |
| Checks | Cents grid instead of semitone pitch classes | 1 h |

**Verdict:** feasible at about one day, after the 12-tone spike works. No generative model writes this music, so the
spec is hand-written or rule-generated. The risk is aesthetic, not technical. Pianoteq would be the higher-quality
microtonal piano (Scala, MTS-ESP), but it is commercial.

## What stays from the old pipeline, and its fixes

The fallback path (ACE-Step demo → transcription, or ACE-Step as the backing) keeps these fixes, independent of the
redesign:

- **ACE-Step lyric skipping.**
  - The LM must emit exactly `duration×5` codes, so make the lyrics fit the duration (our 120 s song needed about
    130 s).
  - Port upstream's planner-CFG fix: a `NO USER INPUT` negative and the assistant turn left open.
  - Reseed TextEncode, not KSampler, because structure is decided by the planner.
  - Rank takes with upstream's attention-alignment score, which reads lyric coverage from DiT cross-attention without
    decoding audio.
- **ACE-Step clipping.** The VAE output is unbounded. Add a −1 dBTP true-peak limit right after `VAEDecodeAudio`.
- **Timbre and tasks in ComfyUI.**
  - Decouple the timbre reference from cover mode with about a 20-line patch.
  - Lego, repaint and extract need about 150–250 lines of custom nodes, or the upstream ACE-Step-1.5 CLI on the shard.
- **Separation.**
  - kijai MelBand runs in fp32 with overlap fixed at 2. Use audio-separator with native fp16 and overlap 2–4 instead.
  - Drop Gabox denoise-debleed (instrumental target).
  - Route the de-reverb `reverb` residual back into the instrumental or FX bus.
- **RVC.**
  - Use `RVC_FIXES` once the listening test confirms it.
  - The pack has ten fail-open paths. Always assert output ≠ input (correlation) and the sample rate.

## Plan, cheapest decisive step first

1. **Listening test of A/B round 1** (Kirill, about 20 min; steps in `2026-12-20-rvc-ab-round-1.md`). Decides
   whether `RVC_FIXES` becomes the default.
2. **Lyric-import spike, CPU only, about 1 hour:**
   - Claude drafts 8 bars of an RU verse as MusicXML with `<lyric syllabic>`. music21 validates it.
   - Pianist Transformer renders the piano part and exports the tempo map.
   - Import the melody with that tempo map into OpenUtau.
   - Check three things: Cyrillic syllables land on the right notes; tempo changes are honoured; piano (sfizz) and
     vocal onsets agree.
   - Also confirm that `alter=0.5` is truncated on import (motivates the `tuning` route).
3. **One-verse symbolic spike** (about half a day). A full 16–24-bar RU verse through the whole new chain:
   - render the vocal with CHiAKi, then fixed RVC;
   - mix;
   - score against the current chain with `ab_eval.py`, gated clicks and Whisper WER.
4. **Build the validator and the prosody checker** (about 1.5 days), then the auto-voicer (about half a day).
5. **ACE lego lottery** (1 hour), only to see whether it beats step 3 on the same metrics.
6. **Microtonal branch** (about 1 day), after step 3 works.

## Todo: studio steps and model directions not yet built

Added 2026-12-20 after the drafting comparison and the first spec-to-audio renders. Writing our own ComfyUI nodes is
cheap, so a capability that stock nodes hide is not out of reach.

**Studio steps, cheap ones built 2026-12-20:**
- Demo approval gate: `scripts/music_spec/listening_pack.py` builds a blind plain-tone pack; approvals go to
  `data/song_spec/approvals.json`; `yue2_render.py` refuses unapproved drafts unless `--unapproved`.
- Take selection and comping by adherence: `scripts/music_spec/adherence.py` (pYIN + DTW against the spec, per
  phrase). Choosing phrases works now; splicing them needs the stem pipeline (one shared tempo map across takes).
- Song form in the lead sheet: instrumental sections and `repeat: <section>` in `compose.py`.

**Studio steps, todo:**
- Brief and reference tracks before drafting: mood, form, two or three reference songs.
- Key chosen for the singer: tessitura and passaggio, open vowels on high or long notes; G2 only checks the range.
- Whole-song form: full lyrics (verse 2, bridge, final chorus are in `scripts/music_pipeline_shard/build_workflow.py`)
  need stress marking, then drafts of the whole song.
- Lyric craft checks: rhyme, vowel on long or high notes, consonant clusters.
- Producer notes and rewrite: a critique-and-revise loop on whole-song quality, outside the fair comparison.
- Vocal editing: tune and time to the written melody (the spec makes this automatic), doubles, harmonies, backing vocals.
- Mastering against a reference track, with a final QC pass (gated clicks).
- Syllable-to-note channel at render time: YuE2 receives plain lyrics and places syllables itself, so the spec's
  placement is lost. Options: a custom node that passes timed lyrics, or the symbolic chain (OpenUtau) where the
  score carries the syllables.

**Model directions from the architecture reviews (agreed 2026-12-20), in this order:**
1. **ACE-Step lyric-coverage score (AAS):** cross-attention of fixed DiT heads, one partial forward per candidate,
   no training. Rerank best-of-N and flag skipped lines. A ComfyUI attention patch plus about 200 lines ported from
   upstream `dit_score.py`/`_dtw.py` (`sources/2026-12-20-music-pipeline-arch/report-ace-step.md`).
2. **ACE-Step planner CFG fix:** port upstream's `NO USER INPUT` negative and open assistant turn; set duration to
   what the lyrics need.
3. **ACE-Step timbre reference, decoupled from cover mode, then an optimised timbre token** (a single 2048-d vector,
   tuned on minutes of the target voice). A custom node; a possible voice parameter without RVC.
4. **ACE-Step lego and repaint in our own node:** vocal over a backing we supply, and phrase re-takes for comping.
5. **YuE2 melody mode** to write an accompaniment around a fixed vocal line.
6. **Reward LoRA** on the ACE DiT (AAS + Whisper), only if 1 and 2 are not enough.

## Open questions

- **Who owns the spec.** Answered 2026-12-20: Claude, Kimi and YuE2 all draft, the scorer judges, a listening pack approves demos (`2026-12-20-song-spec-drafting-comparison.md`).
- **OpenUtau has no headless render.** The vocal render is a GUI export. CHiAKi's terms forbid extracting its weights
  for a scripted DiffSinger run. Does that matter for throughput?
- **Licences:**
  - Sayano (RVC voice): unstated.
  - unwa and Gabox separator weights: unstated.
  - anvuew de-reverb: GPL-3.0.
  - YuE2 weights: CC BY-NC 4.0 with an individual-creator exception.
  - Salamander: CC-BY 3.0, attribution needed.
  - Aria may memorise Chopin.
- **Russian sung-vowel alignment** for the lyric-coverage check is untested.
