# Making the guide vocal sound natural before ACE-Step sees it

Date: 2026-12-21. Scope: the OpenUtau (Awata Weak v3) guide vocal that ACE-Step 1.5 covers with the noised-guide
start (K=2 of 8). ACE copies the guide's synthetic qualities. We want the guide to carry notes, rhythm and word
timing only. Raw sources: `fetch-log.jsonl`, `raw/`, `text/`, `cards/` in this folder. Probe: `probe/`.
Community opinion (forums, blogs) is marked second-hand. No GPU jobs were run and no model weights were downloaded.

## Bottom line

- **Most of the "flat, stepwise" pitch line comes from our own harness, not from the voicebank.** Awata ships a
  DiffSinger pitch model (`dspitch/pitch.onnx`, `use_expr: true`), but OpenUtau runs it only through
  "Load rendered pitch" (a batch edit) or live pitch mode, and live pitch mode is off by default
  (`Preferences.RealTimePitchMode = Off`). `ou_headless` calls neither. All 194 notes of
  `exp_output/final_v3/builds/v3b_en_r1f/openutau/vocal.ustx` have `vibrato length: 0` and the default
  -40..+40 tick portamento. The PITD curve is declared but empty. So every guide we built was sung on note-steps
  with an 80-tick glide. That is OpenUtau's raw base pitch, the line a DiffSinger user would never export.
- **Measured (CPU, pyin, `probe/pitch_motion.py`, output in `probe/pitch_motion_baseline.txt`).** Median
  in-note pitch movement, and the share of held notes (300 ms or longer) that have vibrato:

  | audio | in-note std, median (cents) | p90 | held notes with vibrato |
  |---|---|---|---|
  | Awata dry guide (v3b EN) | 1.4 | 24.3 | 0.00 |
  | ACE plain take v3b EN (ACE's own tune) | 13.1 | 39.1 | 0.38 |
  | ACE plain take v3 EN | 16.8 | 36.3 | 0.41 |
  | ACE K=2 cover take (v3 EN, seed 1) | 4.4 | 11.5 | 0.16 |

  The K=2 cover loses about two thirds of ACE's natural in-note movement and more than half of its vibrato. That
  is the "synthetic" pitch line in numbers. (Vibrato here means notes where the 4-8 Hz band holds more than half
  of the detrended pitch power. These are single takes, so treat the numbers as indicative.)
- **Awata's timbre controls are limited.** Its acoustic model has `use_tension_embed`, `use_breathiness_embed`,
  `use_energy_embed` and `use_voicing_embed` all set to false, and it has no variance model. The `tenc`/`brec`
  curves therefore do nothing on Awata. Only `clr` (voice colour, now 4 = mature), key shift and speed act on
  its timbre. Oktyabrina and Daisuke (also installed locally) do have tension and voicing embeds and variance
  models.
- **Recommendation:** fix the pitch line inside OpenUtau first (free, same voice, no new artefacts). Then,
  separately, try zero-shot singing voice conversion (SVC) of the guide vocal into ACE's own voice for timbre.
  Avoid post-hoc WORLD/PSOLA pitch surgery unless the first step falls short. Keep a lexical guide: hums, "la"
  and "mm" lose the words.

## What each option fixes

| option | pitch line | timbre | local on 5090 | licence | health | new-artefact risk ACE could copy |
|---|---|---|---|---|---|---|
| DiffSinger pitch model in OpenUtau ("Load rendered pitch", `pexp` curve) | yes: overshoot, preparation, drift, some vibrato, learned from the bank's singer | no | yes, CPU ONNX (already used) | MIT (OpenUtau); Awata states "Commercial Use of Voicebank Allowed: Yes" | OpenUtau active (pushed 2026-12-21, 4.8k stars) | low: same vocoder and voice; the model may bend note starts (gate on note-median cents) |
| OpenUtau note vibrato + portamento presets via USTX (`UNote.vibrato`, pitch points) | yes, but parametric: sine vibrato, same on every note | no | yes | same | same | medium: a uniform sine vibrato is itself a "synthetic" signature |
| Post-hoc f0 edit: WORLD (pyworld) or PSOLA (Parselmouth) | yes, any f0 you design (Saitou model) | no | CPU | pyworld MIT; Parselmouth GPL-3.0 (fine as a tool) | both maintained | medium-high: WORLD resynthesis adds buzz/phasiness to an already vocoded voice |
| Zero-shot SVC into ACE's voice (Seed-VC SVC model, SoulX-Singer-SVC) | keeps the source f0 exactly, flat or not | yes | yes, about 200 M-param DiT (Seed-VC) | Seed-VC GPL-3.0 code and weights; SoulX-Singer Apache-2.0 | Seed-VC **archived** (last push 2025-04); SoulX-Singer active in 2026 (1.2k stars, last push 2026-05) | medium: BigVGAN/flow artefacts at high notes; timbre averaging. Gate on pitch and onset fidelity |
| Trained SVC (RVC v2, DDSP-SVC) on separated ACE plain-take vocals | keeps the source f0 (RMVPE) | yes | yes, training takes minutes to an hour | MIT (both) | RVC maintained (39.7k stars, pushed 2026-08); DDSP-SVC active (pushed 2026-11); so-vits-svc **archived**, AGPL | medium: needs at least 10 min of clean voice; we have only 4 plain finals (2 EN, 2 RU) plus separation bleed |
| Different SVS engine (SoulX-Singer score mode, Synth V 2, other DiffSinger banks) | yes if the engine predicts f0 | yes | depends, see *Better guide singer* | varies | varies | varies; language mismatch costs words |
| Studio processing (EQ, saturation, doubling, reverb) | no | marginal | yes | n/a | n/a | high for anything time-based (ACE copies it as the room or the voice) |

### Expression inside OpenUtau (spike first)

- **Mechanism.** `LoadRenderedPitch` (`OpenUtau.Core/Editing/NoteBatchEdits.cs`) runs the bank's pitch model per
  phrase and writes the result into the PITD curve, relative to the base pitch. The render then uses it. The
  model's `expr` input is the `pexp` curve (0-100, default 100 = full expressiveness;
  `DiffSinger/DiffSingerPitch.cs`). Diffusion steps for pitch come from `Preferences.DiffSingerStepsPitch`
  (our harness sets 10). A second-hand blog post confirms the GUI path (Notes > Batch edits > Load rendered pitch)
  and that it is little used: https://utausnr.blogspot.com/2025/02/wiki-wednesday-311-voicefaces-cloter.html
- **Harness change (small).** In `scripts/music_symbolic/ou_headless/Program.cs`, after the phoneme wait, call
  `new LoadRenderedPitch().Run(doc, part.Id, Array.Empty<Guid>(), DocManager.Inst)` for each voice part, pump
  until the PITD curve is written, then render. Gate this behind an edits key, e.g.
  `{"load_rendered_pitch": true, "curves": {"pexp": 100}}`. Also save the USTX after the edit, so the pitch is
  inspectable and reproducible. Pitch is a diffusion sample, so fix a seed if OpenUtau exposes one; otherwise
  cache the USTX with its PITD and reuse it.
- **Programmatic vibrato as a fallback or supplement.** `UNote.vibrato` has length (% of note), period (ms),
  depth (cents), in/out (fade %), shift, drift and vol_link. Defaults are period 175 ms (5.7 Hz), depth 25 cents,
  length 0. Natural targets from Saitou et al. (Interspeech 2009, table 1,
  https://staff.aist.go.jp/m.goto/PAPER/INTERSPEECH2009saitou.pdf): rate 4.8-5.3 Hz for trained amateurs and
  6.3 Hz for a professional; extent 41-57 cents for amateurs and 65 cents for the professional (their extent
  convention; check whether OpenUtau's depth means peak or peak-to-peak before copying the numbers); overshoot
  extent 11-18 %. Vibrato only on held notes, with an onset delay (fade-in 30-50 %), and a randomised
  rate (±0.3 Hz) and depth (±20 %) per note, so it is not uniform. Saitou's 2007 model
  (https://staff.aist.go.jp/m.goto/PAPER/WASPAA2007saitou.pdf) generates overshoot and preparation as damped
  second-order responses, vibrato as a 4-7 Hz oscillation, and fine fluctuation as low-passed noise above
  10 Hz. Their perception tests found overshoot affects naturalness most (Saitou 2005, second-hand via search
  snippet). That favours the pitch model, which learns overshoot and preparation, over a vibrato-only fix.
- **Other expression curves.** On Awata only `clr`, `pexp`, PITD, `dyn`/`vol` and phoneme timing act. Breathiness,
  tension and energy need a bank with a variance model (Oktyabrina, Daisuke, Chiaki). Note that
  `voice.py` DEFAULTS sets `tenc: -20`, while `awata_mature.json` sets no curves. On Awata `tenc` would be a no-op
  either way.

### Pitch humanisation after rendering

- **WORLD (pyworld, MIT, maintained) or PSOLA (Parselmouth/Praat, GPL-3.0, maintained)**: extract f0, add
  Saitou-style overshoot/preparation/vibrato/fine fluctuation per note (note boundaries are known exactly from
  `vocal.phonemes.json`), then resynthesise. This works on any voice, including SVC output. Risk: WORLD
  resynthesis of a vocoded voice usually adds buzz and phasiness (from general knowledge; not measured here). ACE
  at K=2 keeps roughly 10 % of the guide signal, so it may copy the texture. PSOLA is cleaner for small shifts
  (tens of cents) but can double-period on fast vibrato. Use this only if the OpenUtau pitch model is not enough,
  or as the f0 editor inside the SVC route (edit the f0, then feed it to an SVC model that takes an explicit f0).
- A 2026 paper on independent vibrato rate/extent control in SVC exists
  (https://arxiv.org/abs/2606.17126); it is research code, not a tool to adopt.

### Singing voice conversion of the guide into ACE's own voice

- **Idea.** Take a clean 10-30 s stretch of the *separated vocal of an ACE plain take* (ACE's own voice, no real
  person copied) as the zero-shot reference, and convert the Awata guide vocal to it. Then mix with the
  accompaniment as now.
- **Does it keep our notes and timing?** For the f0-conditioned models, yes by design. Seed-VC's SVC mode
  (`--f0-condition True`, `--auto-f0-adjust False`, `--semi-tone-shift 0`; README
  https://github.com/Plachtaa/seed-vc) conditions on the source f0 and keeps the source frame count.
  SoulX-Singer-SVC "converts ... using waveform and F0 inputs" and preserves "melody, rhythm and lyrical content"
  (https://github.com/Soul-AILab/SoulX-Singer). **Consequence:** SVC fixes the timbre but carries over the flat
  pitch line exactly. It must come after the pitch fix, or be fed an edited f0. Verify with a gate, not trust:
  per-note f0 median within 10 cents of the input, and onset cross-correlation lag under 10 ms.
- **Candidates.**
  - **Seed-VC** v1 SVC model (44.1 kHz, Whisper-base content, BigVGAN, 200 M params, 30-50 diffusion steps):
    archived (read-only since 2025-04), GPL-3.0. It still works as a frozen tool. Reference clips of 1-30 s.
  - **SoulX-Singer-SVC** (Apache-2.0 code and weights, released 2026-02, 1.2k stars): trained on 42k h of
    singing, "language-agnostic conversion" for SVC. It is the healthiest open option. Its preprocessing
    pipeline expects vocal separation plus F0 extraction (`midi_transcribe=False` for SVC).
  - **RVC v2 / DDSP-SVC** (MIT): need training on the target voice; the RVC FAQ says at least 10 minutes of
    low-noise speech is recommended (https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI).
    We have 4 plain finals, so this is a second-line option.
  - **HQ-SVC** (https://github.com/ShawnPi233/HQ-SVC): zero-shot SVC for low-resource settings; small project,
    not checked in depth.
  - **Vevo1.5 / VevoSing** (Amphion): its weights are CC-BY-NC-ND-4.0, so ruled out for our use.
  - **so-vits-svc**: archived, AGPL; skip.
- **Risk.** Converting into a voice that ACE itself produced is the safest target: if ACE copies the guide
  timbre, it copies a voice that is already its own. Separation bleed in the reference (reverb, backing
  vocals) can carry into the conversion, so pick a dry, solo stretch.

### Other routes

- **Formant shift / key-shift embed**: Awata's `use_key_shift_embed` lets the guide be rendered in a
  different gender/age colour. This changes which voice ACE hears, but does not make it more human.
- **Adding breath noise**: Awata has no breathiness model. Pasted breath samples between phrases are plausible
  (breaths are part of natural singing; SOS: "removing these entirely will leave you with an unnatural-sounding
  vocal", https://www.soundonsound.com/techniques/vocal-editing-pitch-time). But ACE may copy them as noise. Low
  priority.
- **A different vocoder** (e.g. a community multispeaker vocoder) changes texture, not the pitch line.
  Licensing caught us before with `tgm_hifigan` (see `exp_output/music_symbolic/ru_diction/voice_survey.md`).

### ACE-Step's own behaviour with synthetic sources

- The ACE-Step 1.5 paper (https://arxiv.org/abs/2602.00744) describes cover as "re-synthesizing timbre while
  retaining melodic skeletons via quantized latents" (5 Hz FSQ codes), with a separate timbre encoder (30 s
  reference windows). Nothing published covers synthetic-voice sources specifically.
- Third-party descriptions of `audio_cover_strength` conflict (DiffSynth: step ratio of cover conditioning;
  DeepInfra: also scales the reference clip). Our own node docstring and `cover_core.py` are the authority here.
- Our setup copies through the *noised latent* (K=2 start), not through the codes. That explains why
  continuous detail survives: in-note pitch and timbre texture are in the latent, and the 5 Hz codes cannot
  hold vibrato. It also means any texture we add to the guide (good or bad) passes through at roughly the
  same rate. **Implication:** what we put in the guide must be what we want in the output, apart from the voice
  identity, which the timbre reference and caption can still steer.

## Studio chain for the guide

Rule of thumb: ACE copies whatever is in the guide at about the K=2 share. So guide processing should
*remove* synthetic tells and *add* only what we want in the final song. Mix-stage effects belong on ACE's output.

| studio step | for our guide | why |
|---|---|---|
| Pitch correction (Melodyne/Auto-Tune) | not needed (the guide is already perfectly in tune) | Our problem is the opposite |
| "Humanising" a perfectly tuned line (the reverse of tuning) | **helps, most important** | Via the DiffSinger pitch model or the vibrato/overshoot presets above. SOS advises targeted rather than global tuning "to preserve natural pitch variation" (https://www.soundonsound.com/techniques/mixing-pop-vocals, https://www.soundonsound.com/techniques/vocal-editing-pitch-time) |
| Timing alignment | neutral (already grid-exact) | Word timing is the thing we want ACE to keep. Micro-humanising onsets (±10-20 ms) is possible later, but it risks lowering melody kappa and lyric alignment. Not first |
| Breath editing: removal | neutral (a synth has none) | |
| Breath editing: adding breaths | slight help, at a risk | Natural, but ACE may copy noise. Test only after the pitch fix |
| EQ: high-pass (80-100 Hz) | neutral to slight help | Removes rumble the vocoder may leave; harmless |
| EQ: mud cut (200-400 Hz) | neutral | Taste; ACE will make its own mix |
| EQ: presence boost | hurts slightly | Brightening "gets abrasive before it's airy" (SOS pop-vocal mixing, second-hand via search summary); it adds a tell |
| EQ: de-harshing resonances (2-5 kHz narrow cuts, typical of vocoded/concatenative voices) | **helps, cheap** | Removes a synthetic texture cue before ACE copies it. Dynamic EQ or narrow notches found by comparing the long-term spectrum with an ACE plain vocal. Second-hand guidance for AI vocals: https://www.sonarworks.com/blog/learn/mastering-ai-vocals-eq-and-compression-tips |
| De-essing | neutral to slight help | DiffSinger sibilants can be sharp; mild only |
| Compression | neutral | Levels the guide; ACE renormalises anyway. Light (2:1) is fine |
| Saturation / exciters (to mask vocoder artefacts) | **hurts** | Adds harmonics that ACE copies; masking is not removing |
| Doubling / ADT / harmonies | **hurts** | ACE would copy a second voice or chorus; harmonies belong in the caption or in ACE's output |
| Reverb / delay | **hurts** | The guide is dry on purpose (capA_dry). Reverb is copied as room and blurs onsets. Apply on the final ACE output |

Belongs on the final ACE output instead of the guide: compression and the bus chain, presence/air EQ,
de-essing of ACE's own sibilants, reverb and delay, doubling and harmonies, limiting.
Usual chain order for reference (vendor blogs, second-hand): pitch correction, cleanup, subtractive EQ,
compression, de-essing, additive EQ, saturation, then reverb/delay on sends
(https://www.izotope.com/en/learn/crafting-a-basic-vocal-chain.html).

## Better guide singer

Evidence we already have on non-lexical and cross-language guides (`exp_output/ace_ru_cover/report.md`, H1a/H1b,
K=0, excerpts): hum, "la" vocalise and flute leads lose the words (lyric recall 0.00-0.44). An EN Awata guide
with RU lyrics scored kappa 0.36, against 0.455 for the RU guide. ACE takes its syllable plan from the guide, so
**syllable onsets must stay in the guide**. "Mm" and "moo" rehearsal sounds would lose the words for the same
reason (same mechanism as the "la" vocalise), so they are not recommended. A language-mismatched voice is
acceptable only if it sings the *target-language phonemes* through a cross-language phonemizer. A voice singing
its own language over our rhythm is not.

Ranked shortlist:

1. **Same Awata, with its pitch model on** (`LoadRenderedPitch`, `pexp` 100 and 60). This costs nothing, has no
   licence change and keeps the RU/EN phonemizers we tuned. It fixes the pitch line, not the timbre.
2. **Oktyabrina DS v1.1 (local, commercial use allowed per the voice survey)**, with its pitch *and* variance
   models (tension, voicing). It is a Russian-native bank, so it may be the most natural RU option. Check the
   `tgm_hifigan` vocoder licence catch noted in `voice_survey.md` before production use. Daisuke is for
   evaluation only (its terms need permission for commercial use).
3. **SoulX-Singer score mode** (Apache-2.0, zero-shot from a prompt voice, so it can use ACE's own plain-take
   vocal as the prompt). It supports Mandarin, English and Cantonese only, so it is EN guides only. Inputs are
   lyrics plus MIDI notes, with metadata from its preprocessing pipeline. It probably gives the most human
   timbre and pitch of the open options. RU through an EN model would mispronounce, which H1b shows costs
   kappa.
4. **SoulX-Singer-SVC or Seed-VC on top of 1 or 2**: covered in the SVC section above. Both languages work,
   because SVC is language-agnostic.
5. **Synthesizer V Studio 2 Pro**: commercially the most natural, scriptable (JS/Lua inside the editor). But the
   free Basic edition is discontinued (14-day trial only, https://dreamtonics.com/download-free-trials), it is
   paid per account, and Linux is not officially supported for v2. Forum users report running it via Wine
   (second-hand: https://forum.dreamtonics.com/t/consider-supporting-linux-for-synthesizer-v-studio-2/1168). It
   is a GUI app, not a Python library. Reject for the batch pipeline; at most a one-off manual render for
   comparison.
6. **YingMusic-Singer**: code is MIT but the weights are CC-BY-NC-4.0; zh/en only; small (80 stars). Research
   comparison only.
7. **NNSVS / ENUNU**: NNSVS has been stale since 2023-10; ENUNU is small (111 stars). It is behind DiffSinger;
   skip. **Vevo1.5**: weights are NC-ND; skip. **CeVIO / Vocaloid**: Windows/macOS GUI products, no Linux
   batch; comparison only.

DiffSinger voicebanks in general: there is no ranked naturalness list (the search found only individual pages,
e.g. the multilingual Apollo baritone, https://sites.google.com/view/cabaretike/downloads/apollo-diffsinger).
Voice choice remains an empirical A/B. The project's voice survey already lists the RU-capable banks.

How to test a candidate singer: render the same build (v3b EN, plus RU v3b) with each voice, its pitch model
on. Run the guide-level gates (below), then ACE K=2 with 4 seeds, and compare with the Awata+pitch-model arm.

## Ranked recommendation: what to spike first

1. **P1: Awata + DiffSinger pitch model (harness change only).** Highest expected gain per hour. It targets the
   measured failure (1.4 cents in-note movement, no vibrato) at its root, adds no new artefact class and needs
   no new weights or licences. CPU-only render, so it can run while the GPU is busy; only the ACE takes need the
   GPU.
2. **P2: P1 plus a stochastic vibrato/overshoot layer on held notes**, only if P1's guide still has fewer than
   about 30 % of held notes with vibrato. Either OpenUtau note vibrato (randomised per note) or a Saitou-model
   PITD overlay.
3. **P3: Zero-shot SVC of the P1 guide into ACE's voice** (SoulX-Singer-SVC first, because of its licence and
   health; Seed-VC second). Reference: a dry 20-30 s stretch of the separated vocal from
   `exp_output/music_symbolic/finals/umka_v3b_en_plain.flac` (EN) or `umka_v3b_ru_plain.flac` (RU). This needs
   weight downloads and the GPU, so schedule it after the current run.
4. **P4: Oktyabrina (RU) as the guide singer**, with pitch and variance models: a voice A/B against P1 on RU.
5. **P5: SoulX-Singer score-mode EN guide** with an ACE-voice prompt: only if P3 shows that timbre is still the
   limiting factor.
6. Studio-chain clean-up (narrow de-harshing EQ, high-pass, mild de-ess) as a cheap add-on to whichever arm
   wins. No reverb, saturation or doubling.

## Probe design (P1, then the same harness for P3/P4)

**Inputs.**
- Build `v3b_en_r1f` (EN main) and `v3b_ru_c1f` (RU main), unchanged scores.
- Arms:
  - A0: the current render (baseline, already exists).
  - A1: `load_rendered_pitch` with `pexp` 100.
  - A2: `load_rendered_pitch` with `pexp` 60.
  - Optionally A3: A1 plus randomised note vibrato on notes of 480 ticks or longer (rate 5.0-6.0 Hz, depth
    matched to the Saitou extents, fade-in 40 %, ±20 % depth jitter).
- Guides: `exp_output/final_v3/scripts/render_guides.py`, unchanged, same accompaniment and E4/G4 heights as in
  ace_en_cover.
- ACE: the same settings as the ace_en_cover production cell (K=2, cs 1.0, capA_dry, timbre none). 4 seeds
  per arm per language, ranked with `picks.py`.

**Guide-level gates (no GPU, before any ACE take).**
- In-note movement: `probe/pitch_motion.py` on `vocal_dry.wav`. Target median std of 8-20 cents, and 25-45 % of
  held notes with vibrato (the ACE plain-take range is 13-17 cents and 0.38-0.41).
- Note fidelity: per note, the median f0 over the middle 60 % of the note, minus the score pitch.
  |median| at or below 15 cents on 95 % of notes. Onset times from `vocal.phonemes.json` are unchanged by
  construction. This catches a pitch model that "reinterprets" notes.
- Intelligibility: Whisper (EN) and GigaAM (RU) WER on the guide vocal, not worse than A0.
- Listening: 3 phrases per arm, A0 against A1/A2.

**Take-level measures (ACE output).**
- In-note movement on the separated take vocal (`pitch_motion.py`). Success: K=2 takes move from 4.4 cents and
  0.16 toward the plain-take 13-17 cents and about 0.4.
- Melody: whole-song `dtw_kappa` and per-line `exp_output/ace_en_cover/probes/line_melody.py`. Must not fall more
  than 0.05 below the A0 K=2 median.
- Closeness to the guide voice: `exp_output/ace_en_cover/probes/guide_leak.py` (vocal sim, and MFCC distance to
  Awata). For P3, also a speaker-embedding cosine of the take vocal against the ACE plain vocal and against
  Awata. The goal is closer to ACE's plain voice, farther from Awata.
- Lyrics: the harness recall and skipped lines, unchanged gates. Ringing, start level and buzz as in the
  existing harness.
- Listening: blind A/B of the best pick per arm, asking specifically "which sounds less synthetic?".

**P3 additions (SVC).** Before ACE, an SVC fidelity gate on the converted guide vocal: per-note f0 median
within 10 cents of the input; onset-envelope cross-correlation lag of 10 ms or less; phrase durations
identical within 1 frame; WER not worse. Arms: SoulX-Singer-SVC and Seed-VC (30 steps, f0-condition on,
auto-f0-adjust off), each with 2 reference clips (dry verse and chorus) from the separated plain take.

## Files written

- `docs/research/sources/2026-12-21-guide-voice/report.md` (this file)
- `docs/research/sources/2026-12-21-guide-voice/progress.md`
- `docs/research/sources/2026-12-21-guide-voice/probe/pitch_motion.py` (CPU in-note pitch-motion probe)
- `docs/research/sources/2026-12-21-guide-voice/probe/pitch_motion_baseline.txt` (its output)
- `docs/research/sources/2026-12-21-guide-voice/{raw,text,cards}/`, `fetch-log.jsonl` (all saved sources;
  raw is git-ignored)
