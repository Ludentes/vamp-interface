# Conditioned vocal recording for AI songs: what exists in late 2026, and a pipeline modelled on studio practice

## Summary

- **No open model reliably generates a dry vocal over a backing track we supply.** ACE-Step 1.5 "lego" is the only shipped open feature that tries. Its own issue tracker says it is unreliable: about 1 take in 10 is usable on dense mixes and about 1 in 4 on sparse ones, and the rhythm does not lock to the source ([#1375](https://github.com/ACE-Music/ACE-Step-1.5/issues/1375), [#117](https://github.com/ACE-Music/ACE-Step-1.5/issues/117), [#1286](https://github.com/ACE-Music/ACE-Step-1.5/issues/1286)) [web]. The checkpoint the code expects for lego (`is_lego_sft`, "SFT-stems") has not been released [code]. AutoSing (ETH) is the only paper that does exactly this task. Its repo has 18 stars and no push since January 2025: dead [web].
- **The way professionals work can be reproduced openly with a symbolic spine.** One song file (MIDI) holds key, tempo map, chords and the vocal melody with lyrics on its notes.
  - The piano is rendered from that file: Salamander V3 through sfizz.
  - A guide vocal is sung from that file by a score-driven singing synthesizer: OpenUtau with the DiffSinger voice **CHiAKi**, which is trained on Russian and English, allows commercial use, and explicitly allows conversion with RVC.
  - Our existing RVC model then converts the guide to the target voice.
  - Timing and pitch are exact by construction, the vocal is dry by construction, and no separation is needed.
- **The symbolic route also handles nocturne rubato.** The vocal follows the same tempo map as the piano. Neither ACE-Step nor YuE2 treats tempo as a hard constraint [code/web].
- **English with zero-shot timbre has a good second option:** SoulX-Singer (Apache-2.0, has a ComfyUI node). It has no Russian support: its phoneme set is only English, Mandarin and Cantonese [code].

## How the studio workflow maps to tools

| Studio step | What controls it | Open equivalent |
|---|---|---|
| Arrangement / chart | key, tempo map, chords, form | MIDI or MusicXML song spec, hand-written or drafted by the YuE2 ABC planner |
| Backing recorded first | the chart | Piano MIDI rendered with sfizz + Salamander, or an ACE-Step instrumental |
| Guide or demo vocal | melody, lyrics | DiffSinger/OpenUtau rendering the vocal MIDI |
| Session singer re-records to the click and the guide | target voice | Singing voice conversion (RVC, or SoulX-Singer-SVC zero-shot) applied to the dry guide |
| Mix | stems | Our current mix chain, without the separation step |

## Vocal stage: models that take the backing track as input

| Candidate | Conditions on | Output | Quality evidence | EN/RU | 24 GB / Windows | Licence | Maintenance |
|---|---|---|---|---|---|---|---|
| **ACE-Step 1.5 `lego`, track `vocals`** | backing audio (`src_audio`), caption, lyrics, bpm/key/time signature, optional `reference_audio` timbre | the requested track only. With a partial `repainting_start/end`, the original mix is spliced back outside the region ([#1375](https://github.com/ACE-Music/ACE-Step-1.5/issues/1375)) | Poor without a LoRA. One user: "mostly good for vocals… only with a LoRA… requires a couple minutes of input"; use 2B base rather than XL base. Needs `thinking=False`, otherwise the LM's codes override the source ([#1286](https://github.com/ACE-Music/ACE-Step-1.5/issues/1286)). Maintainer in [#369](https://github.com/ACE-Music/ACE-Step-1.5/issues/369): lego is "not a key selling point" [web] | 50+ languages including `ru` (`VALID_LANGUAGES`) [code] | base or xl-base only, 50 steps; XL fits in 24 GB [web] | MIT | 16.3k stars, pushed 2026-12-14; active [web] |
| YuE (v1) single-track ICL | a 30 s audio prompt (mix, vocal or instrumental), lyrics | joint vocal and instrumental tokens | Dual-track ICL is "generally superior". Instrumental-only prompting is untested for adding vocals [web] | EN/ZH/JA/KO checkpoints | 24 GB | Apache-2.0 (v1 branch) | superseded by YuE2 |
| HeartMuLa "Add vocals to an instrumental" | backing, lyrics, style | a new full song. Their FAQ says the music "is often played again in the same tempo and key. If you need the beat untouched, keep your original file" ([page](https://heartmula.com/add-vocals-to-instrumental)) [web] | online tool only, not in open weights | "almost all languages" | n/a | n/a | not usable locally |
| AutoSing (ETH) | lyrics + accompaniment (semantic-token TTS, WhisperSpeech-style) | vocal | own listening tests only | EN | trained on 32×A100 | none stated | 18 stars, last push 2025-01 (dead) [web] |
| LeVo / LeVo 2 (Tencent) | lyrics + prompt | separate vocal and accompaniment token streams ("dual-track output") | LeVo 2 beats open baselines in its own paper ([2606.30642](https://arxiv.org/abs/2606.30642)) | ZH/EN | — | LeVo weights reported Apache-2.0 | does not accept our backing [web] |

**Verdict.** ACE-Step lego is a lottery to try in a spike, not a pipeline stage. Nothing else open takes our backing and returns a dry vocal [inference].

## Vocal stage: score-driven singing synthesis and zero-shot voice prompts

| Candidate | Input | Output | Quality evidence | EN / RU | VRAM / OS | Licence (code / weights) | Maintenance |
|---|---|---|---|---|---|---|---|
| **OpenUtau + DiffSinger, voice CHiAKi v1.8.1 (2026-12-10)** | notes (MIDI pitch and duration), lyrics per note, phonemizer, expression curves | dry 44.1 kHz WAV | Community voicebank. No published MOS. Recommended range C3–G5 [web] | 13 trained languages including **Russian**, English and Ukrainian. OpenUtau ships `DiffSingerRussianPhonemizer` ("DIFFS RU") [code/web] | ONNX; light, runs natively on Windows (not measured) [inference] | OpenUtau MIT, DiffSinger Apache-2.0. CHiAKi is free; works may be sold with credit; converting with RVC is explicitly allowed ("Guide Vocal: CHiAKi"); extracting the weights is forbidden ([card](https://huggingface.co/chiakic/chiaki-diffsinger)) [web] | OpenUtau 4.8k stars, pushed 2026-12-20; DiffSinger 3.3k stars, pushed 2026-11-19 |
| **SoulX-Singer (2026-02)** | prompt WAV (timbre, 3–10 s) plus target metadata: phonemes, durations, `note_pitch`, `note_type`, f0. Mode `score` (MIDI) or `melody` (F0) | dry vocal | 42k h training data. In Mureka-Synth's test: timbre 3.17, quality 3.54, overall 3.45 MOS, versus ACE Studio overall 3.97 ([2612.01613](https://arxiv.org/abs/2612.01613)) [web] | EN/ZH/Cantonese only. Phone set has 70 `en_` phones and none for Russian [code] | about 6 GB bf16 download (Comfy node page); VRAM not stated | Apache-2.0 / Apache-2.0 | 1.2k stars, pushed 2026-05-29. ComfyUI: Saganaki22 (96 stars, last push 2026-02), RunningHub (18 stars) |
| Vevo2 (Amphion) | text, a melody WAV for prosody (a rendered MIDI works), style reference, timbre reference | vocal | TASLP 2026 | Emilia speech data plus 7k h singing; no Russian evidence [inference] | — | MIT code; **weights CC BY-NC-ND 4.0** ([HF](https://huggingface.co/RMSnow/Vevo2)) | Amphion last push 2026-03; no ComfyUI node found |
| VocalRender (2026-07) | interleaved score: word, (pitch, note value), BPM, plus a timbre prompt | 48 kHz vocal | own paper | Chinese | — | Apache code; weights CC BY-NC-SA | 124 stars |
| YingMusic-Singer-Plus | timbre reference, melody clip, lyrics | vocal | own paper | ZH/EN | — | CC-BY-4.0 badge | 159 stars |
| TCSinger 2 | score, prompts | — | — | multilingual, Russian included (GTSinger) | — | MIT | **no released checkpoints** ("your trained model") [web] |
| Mureka-Synth (2026-12) | MIDI or F0 plus a short reference | vocal | best MOS in this list | ZH/EN | — | technical report only; no weights found (Mureka is a commercial product) [web] | — |

## Voice swap applied to a dry vocal

- **RVC.** Already in our ComfyUI chain through TTS-Audio-Suite. It works on any language, because it converts content features and pitch. MIT, 39.7k stars. On a clean, dry input the bleed and click artefacts from separation do not occur [inference].
- **SoulX-Singer-SVC (2026-03).** Zero-shot, "language-agnostic", Apache-2.0. Uses the same repo [web/code].
- **Seed-VC.** GPL-3.0 and **archived** (last push 2025-04). In its own EVAL.md it beats RVCv2 on speaker similarity but scores slightly lower on DNSMOS quality. R2-SVC builds on it [web].
- **Poly-SVC (2026-05).** Paper only; no code found [web].

## Glue: melody extraction and lyric alignment

- **Melody to MIDI:**
  - **GAME** (openvpi, successor to SOME, MIT, 318 stars, pushed 2026-10). Works "on dirty or separated voice… even accompaniments", outputs float pitches, has adjustable thresholds and a language choice [web].
  - SOME (MIT): 300× real time on a 3080 Ti.
  - basic-pitch (Apache, Spotify): a general polyphonic transcriber.
  - SheetSage2 (with YuE2): transcribes melody, chords, beats and key, so it can get chords from an ACE-Step backing [web].
  - RMVPE: f0 only. Repo last pushed 2024; usually used as a component inside the other tools.
- **Lyric alignment (needed only if we start from a demo recording; the symbolic route needs none):**
  - WhisperX: Russian alignment model `jonatasgrosman/wav2vec2-large-xlsr-53-russian` [code].
  - ctc-forced-aligner: MMS models, 1100+ languages including Russian, BSD-2, pushed 2026-12.
  - MFA: "Russian MFA acoustic model v3.1.0", MIT, pushed 2026-12.
  - All three are speech aligners. How well they handle sung vowels is untested [inference].

## Backing stage: ACE-Step instrumental against the symbolic route

| Route | Control | Quality evidence | Licence | Effort |
|---|---|---|---|---|
| **(a) ACE-Step 1.5 instrumental pass** (XL-sft or XL-turbo on 24 GB) | Explicit: bpm, keyscale, timesignature, duration. Prompt only: instruments, dynamics, mood. **No chords, no tempo map**, so no rubato control | Our current source; strong general quality; under 10 s per song on a 3090 [web] | MIT | Low. But the vocal melody and chords must then be recovered by transcription (SheetSage2 or GAME) |
| **(b) Symbolic: MIDI rendered with sfizz + Salamander Grand V3** | Everything explicit: notes, velocities, pedal (CC64), tempo map, key, chords | Sampled 48 kHz/24-bit grand piano; no learned artefacts; realism depends on how the MIDI is performed [inference] | Salamander **CC-BY 3.0**; sfizz BSD-2 (pushed 2026-12-20); FluidSynth LGPL | Medium: someone has to write or voice the Chopin-style left hand |
| Composer helpers for (b) | **YuE2 ABC planner** (native ComfyUI node `YuE2GenerateABC`) outputs Vocal and Ins melody plus chord symbols. **NotaGen-X** (MIT, 8 GB) accepts only a "Romantic-Chopin, Frederic-Keyboard" style prompt: no key, chord or tempo control [web/code] | — | YuE2 weights CC BY-NC 4.0, with an extra permission for individual creators to monetise output; companies need a licence | — |
| Neural piano renderer | `neuralpiano` (PyPI): the search snippet says 40 GB VRAM; the page was blocked when fetched | — | — | does not fit 24 GB |

Route (b) also produces, from the same MIDI, the exact key, chords, tempo map and melody guide for the vocal stage. That removes transcription and alignment entirely. Recommendation: (b) as the top choice, (a) as the fallback.

YuE2 and MuLaCover are not stem tools: both render a full mix.
- YuE2 has "no… reference-speaker input" and its meter and tempo are "not hard timing constraints" [code].
- MuLaCover takes melody, chord and drum MIDI, but its weights are non-commercial [web].
- Both are useful as demo generators.

## Parameter tables (for the single song spec)

E = explicit numeric or named control; P = prompt only; N = not available. Values are from code unless marked.

### Backing stage

| Parameter | ACE-Step 1.5 (native ComfyUI `TextEncodeAceStepAudio1.5` / Python `GenerationParams`) | YuE2 (`YuE2GenerateMusic`) | Symbolic MIDI + sfizz/Salamander |
|---|---|---|---|
| Key | E `keyscale` combo (17 roots × major/minor) | E via ABC `K:` | E |
| Tempo | E `bpm` int 10–300 (Python 30–300), one value | E ABC `Q:`, soft constraint | E, full tempo map (rubato) |
| Time signature | E `timesignature` combo 2/3/4/6 | E ABC `M:` | E |
| Chords | N | E chord symbols in `full` mode | E |
| Melody | N (lego/cover only) | E `Vocal` / `Ins` voices | E |
| Dynamics | P (`tags`) | P (`style`) | E velocity 1–127, CC64 pedal |
| Instrumentation | P (`tags`); `[Instrumental]` lyrics | P (`style`) | E (sample set) |
| Duration | E `duration` 0–2000 s | E `max_duration` ≤ 900 s | E |
| Language | E `language` combo, including `ru` | P | — |
| Sampling | `seed`, `cfg_scale` 2.0 (0–100), `temperature` 0.85, `top_p` 0.9, `top_k`, `min_p`, `generate_audio_codes`. Python also has `inference_steps`, `guidance_scale` 7.0, `shift`, `infer_method` ode/sde, `audio_cover_strength` 0–1 | `seed`, `mode` full/melody, `temperature` 1.0, `top_p` 0.95, `top_k` 100, `repetition_penalty` 1.2, `cfg_scale` 1.0 | — |
| Timbre reference | E `ReferenceTimbreAudio` (experimental) | N | — |

### Vocal stage

| Parameter | OpenUtau + DiffSinger (CHiAKi) | SoulX-Singer | Vevo2 | ACE-Step lego |
|---|---|---|---|---|
| Voice / timbre | voicebank (CHiAKi); `CLR` voice colour (sub-banks); speaker mix `--spk` in the DiffSinger CLI | E `prompt_wav` 3–10 s + prompt metadata | E `timbre_ref_wav_path`, `style_ref_wav_path` | E `reference_audio` |
| Note input or pitch curve | notes; `PITD` pitch deviation −1200…1200 cents; `PITO` override curve | E `control` score/melody; `note_pitch` (MIDI), `note_type` 1/2/3, frame `f0` | melody **WAV** (`prosody_wav_path`) | N (P only) |
| Base note / transposition | move notes; `SHFT` tone shift ±36 st; `SHFC` curve ±1200 (CHiAKi: stay above −7 st); CLI `--key` int | E `pitch_shift` int (Comfy −12…12), `auto_shift` | E `use_pitch_shift` | P `keyscale` |
| Gender / age | E `GEN` −100…100 and `GENC` curve (CHiAKi: about +42 sounds boyish); CLI `--gender` −1…1 | N | N | P |
| Vibrato | E per note: length 0–100 %, period 5–500 ms, depth 5–200 cents, in, out, shift 0–100, drift −100…100, volLink | only through the f0 curve in `melody` mode | from the melody WAV | P |
| Breathiness | E `BREC` −100…100 | N | N | P |
| Tension | E `TENC` −100…100 | N | N | P |
| Energy / dynamics | E `DYN` −240…120, `VOIC` 0–100 (default 100), `VOL` 0–200 | N | N | P |
| Expressiveness | CLI `--expr` 0–1 (variance model) | N | `temperature` 1.0, `top_k` 25, `top_p` 0.8 | P |
| Phoneme durations | predicted by the variance model, editable per phoneme (`UPhonemeOverride`); `VEL` consonant velocity 0–200 | E `duration` per token | N (`target_duration` only) | N |
| Language | E phonemizer ("DIFFS RU", English) | E Mandarin/English/Cantonese | P (text) | E `vocal_language` |
| Quality knobs | render steps (CHiAKi: acoustic 20, variance 40, pitch 10); CLI `--steps`, `--depth` 0–1 | `n_steps` 32 (16–64), `cfg` 3.0 (1–5), `fp16` | `flow_matching_steps` 32 | 50 steps, CFG, `thinking=False` |

### Voice-swap stage

| Parameter | RVC (TTS-Audio-Suite, our current settings) | SoulX-Singer-SVC | Seed-VC (archived) |
|---|---|---|---|
| Target voice | trained `.pth` + index | E `prompt_wav_path` (+ prompt f0) | E `--target` 1–30 s |
| Transpose | E `pitch` (semitones) | E `pitch_shift`, `auto_shift` | E `--semi-tone-shift`, `--auto-f0-adjust` |
| F0 method | E `pitch_detection` rmvpe/fcpe/crepe, `crepe_hop_length`, `filter_radius` 3, `f0_autotune` | f0 `.npy` input | E `--f0-condition` |
| Timbre leakage / consonants | E `index_ratio` (0.40 now), `consonant_protection` (0.33), `volume_envelope` (0.25) | — | — |
| Quality knobs | — | `n_steps` 32, `cfg` 3.0 | `--diffusion-steps` 30, `--inference-cfg-rate` 0.7, `--length-adjust` |

### Glue

| Parameter | Tool and setting |
|---|---|
| Melody to MIDI | GAME `infer.py extract` (boundary and presence thresholds, language, `--output-formats mid,txt,csv`); basic-pitch `onset_threshold`, `frame_threshold`, `minimum_note_length` (ms), `minimum_frequency`, `maximum_frequency`, `multiple_pitch_bends`, `melodia_trick`, `midi_tempo` |
| Alignment | WhisperX `align(... interpolate_method="nearest", return_char_alignments)` with the Russian wav2vec2 model; ctc-forced-aligner (MMS); MFA Russian v3.1.0 |

## Recommended pipeline, each stage with a top choice and a fallback

1. **Song spec.** One MIDI or MusicXML file holds the tempo map (rubato), key, meter, chord track, the vocal melody with lyrics on its notes, and dynamics.
   - Top: draft it with `YuE2GenerateABC` (full mode, in ComfyUI), edit the result, and convert ABC to MIDI (for example with music21 [inference]); or write it by hand in MuseScore.
   - Fallback: an ACE-Step demo, with melody transcribed by GAME and chords, beats and key by SheetSage2. Separation then serves only transcription and never reaches the final audio.
2. **Backing.**
   - Top: piano MIDI (Chopin-style left-hand arpeggios voiced from the chord track) rendered by sfizz with Salamander V3, giving a dry stem.
   - Fallback: ACE-Step 1.5 XL instrumental with keyscale, bpm and timesignature set; a fixed tempo only.
3. **Guide vocal.**
   - Top: OpenUtau-Chiaki (Windows build): import the vocal MIDI, choose the DIFFS RU or English phonemizer, shape the curves, export a dry WAV.
   - English alternative: SoulX-Singer in score mode through the ComfyUI node.
   - Experimental: ACE-Step lego (vocals) with a LoRA.
4. **Singer.**
   - Top: our existing RVC model with the current settings, transposed −12 if the guide is CHiAKi (female) and the target is male.
   - Fallback: SoulX-Singer-SVC zero-shot (Apache).
5. **Mix.** The current chain, with no separation step.

Risks:
- **Russian stress:** the G2P must choose the stress, so lyrics may need manual stress or phoneme overrides [inference].
- **No headless render:** I found no headless OpenUtau render command, so step 3 is a GUI export. CHiAKi's terms forbid extracting its weights for a scripted DiffSinger run [code/web].
- **No ComfyUI node for DiffSinger or OpenUtau.**

## Cheapest spike to validate it

Scope: one Russian verse of 16–24 bars, about half a day, with GPU needed only for RVC.

1. Hand-write the MIDI: melody, chords, a left-hand arpeggio pattern, and a tempo of about 60 with one ritardando.
2. Render the piano: `sfizz_render` with Salamander V3.
3. Import the melody MIDI into OpenUtau-Chiaki, add the Russian lyrics, and export the WAV.
4. Convert it with the current RVC model and settings (`build_rvc_ab.py` S1).
5. Mix, then score it with our existing `ab_eval.py` against the current ACE-Step → RoFormer → RVC chain: the +5 dB harshness at 2–6 kHz, clicks, and bleed. Also measure the Whisper word error rate on the dry vocal for Russian intelligibility.

This is decided by metrics, which fits our rule that reviewer judgement is the bottleneck. An optional second arm, at about 1 hour extra: the same English verse through SoulX-Singer (score mode, ComfyUI) against CHiAKi + RVC.

## Files written to disk

Everything is under `/home/newub/w/vamp-interface/docs/research/sources/2026-12-20-conditioned-vocal/`.

- `progress.md`: a log line per milestone.
- `web/fetch-log.jsonl`: 65 entries, with `raw/` (58 originals), `text/` and `cards/`.
  - Seven fetches failed and are logged: the SongGeneration README (404), the AutoSing openreview PDF (403), the AutoSing samples page (404), two wrong NotaGen URLs (404), the ComfyUI_NotaGen README (404), and an MFA page URL (404). The AutoSing paper was saved from tik-db.ee.ethz.ch instead.
  - The PyPI `neuralpiano` page came back with HTTP 200 but its content is a bot challenge, so its 40 GB figure comes from a search snippet only.
- `web/gh-issues/`: ACE-Step 1.5 issues #117, #311, #369, #809, #1048, #1088, #1255, #1286 and #1375 as JSON (through `gh`), plus `README.json`.
- `repos/`: shallow clones, with SHAs recorded in `repos/SHAS.txt`.
  - ACE-Step-1.5 @2e59c9d0 (2026-12-14)
  - Amphion, sparse checkout of vevo2 @26f68831
  - DiffSinger @17d8140b
  - OpenUtau, sparse checkout of Core @3e6360b2 (2026-12-19)
  - seed-vc @51383efd (archived)
  - SoulX-Singer @81aeb3ae
  - YuE (YuE2) @1116bea7
  - `YuE2-technical-report.txt` (pdftotext of the report in the YuE repo)
- Not archived: one helper script at `/tmp/claude-1000/s/252943243175/scratchpad/save.sh`, which wraps `save_source.py`; a scratch copy of the YuE2 report text at `/tmp/claude-1000/s/252943243175/scratchpad/yue2.txt` (the archived copy is in `repos/`). I read the local `/home/newub/w/ComfyUI/comfy_extras/nodes_ace.py` and `nodes_yue2.py` but did not copy them. I made no edits outside the archive directory.
