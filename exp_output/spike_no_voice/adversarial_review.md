# Adversarial review: the "no synthetic voice" spike and the ideas behind it

Reviewer: subagent, 2026-12-21, read-only (no GPU, no ComfyUI, no downloads). Brief: break the ideas, don't approve
them. I read: `docs/research/2026-12-21-spike-no-synthetic-voice.md`, `2026-12-21-ace-direct-conditioning.md`,
`exp_output/ace_direct/{report.md,results/codes_probe.md,results/scale_probe.md,scripts/*}`,
`2026-12-21-guide-voice-humanising.md`, `2026-12-21-synthetic-voice-in-covers.md`, `2026-12-21-guide-pitch-model-en.md`,
`2026-12-21-guide-pitch-ru-vowel-fix.md`, the backlog's *Remove the middle man*, `exp_output/ace_ru_cover/report.md`
(register analysis), `exp_output/ace_en_cover/report.md` (K=1/2/3 cells), the cover node
(`~/w/ComfyUI/custom_nodes/ace_cover_control/{__init__,cover_core}.py`), the drivers
(`exp_output/{ace_cover,guide_pitch_ru}/scripts/run_cover.py`), ComfyUI's `comfy/ldm/ace/ace_step15.py` (FSQ,
tokenizer), `comfy/text_encoders/ace15.py` (LM code sampling), `comfy/model_base.py` (ACE 1.5 extra_conds), and this
folder's `scripts/make_voice_guides.py` plus `guides/` (only to see what A1/A2 will actually feed ACE).

The one-line verdict: the spike as designed is more likely to measure **the flatness of the voiceless carrier** than
the **absence of Awata's timbre**, and neither of its outcomes can justify training the adapter. Most fixes are cheap.

## What the code actually does (checked)

- **Cover strength gates the hints, at every remaining step.** `cover_core.cover_steps = int(N·s)`; with s=1.0 and
  N=8 every step, including the last detail steps, sees the guide hints (`prepare_condition`, `state.cover`). So in
  the production cell the codes act over the whole trajectory, not just early structure. This matters for idea 1:
  the codes path is never "off" late, where fine timbre and in-note texture are decided.
- **K is a real-latent SDEdit start.** `KSamplerAdvanced(latent_image=VAEEncode(guide), start_at_step=K,
  add_noise)`. With shift 3, 8 steps, `simple` scheduler, step 2 sits at t=0.75, sigma = 3·0.75/(1+2·0.75) = 0.90:
  x = 0.90·noise + 0.10·guide (power SNR about 1.2 %; the latent's per-element std is about 1). K=1 is sigma 0.955
  (4.5 % amplitude), K=3 is sigma 0.833 (17 %). The doc's "about 10 % signal" is right in amplitude.
- **Codes and noised start can be sourced separately with no node change.** `AceStepCoverControl.guide` (codes) and
  the `KSamplerAdvanced.latent_image` (start) are two different graph inputs; today the driver wires both to node
  "11". A1 is a driver change only. Answer 8 ("cannot be built") will not trigger for A1/A2.
- **Our node ignores `audio_codes`.** `make_prepare_condition` drops ComfyUI's `audio_codes` and always tokenizes
  `state.guide`. Route "pitch-limited LM codes" therefore needs a node change (codes list → `quantizer.get_output_from_indices`
  in fp32 → detokenizer), and the bf16 index-sum bug recorded in `cover_core.CoverState.hints` applies to it. "About
  a day" is plausible but not free.
- **FSQ digit analysis is mechanically sound.** `fsq_input_num_quantizers=1`, levels [8,8,8,5,5,5], basis is cumprod,
  `digits(idx) = (idx // BASIS) % LEVELS` matches `FSQ.indices_to_codes`; `encode_codes.py` asserts its indices equal
  `ResidualFSQ.forward`. FSQ digits are independent scalar quantizers, so per-digit analysis is legitimate (unlike VQ).
  The problems are in what was inferred, not in the decoding (see idea 2).
- **The A1/A2 carriers are flat score renders.** `make_voice_guides.py` builds the sine/flute lead from score MIDI via
  `ace_ru_cover/scripts/make_guides.py`: `synth_sine` has `glide_s=0, vib_cents=0` (dead flat, step transitions);
  `synth_flute` has 15 c vibrato after 250 ms, no glides, no pexp-style drift. A0's guide is pexp60fixvib (in-note
  ~11.5 c, 39 % held notes vibrating). Lead RMS is matched (active RMS 0.13 for recon, sine and flute; checked on
  `guides/*_lead.flac`), so loudness is not the confound; pitch motion is.

## Idea 1: "the synthetic sound enters mainly through the noised start, not the codes"

**Verdict: weak, and partly contradicted by the project's own later data.**

Evidence offered: one MFCC-distance contrast (K=2 `fix_3` 31.4 vs a K=0 baseline 37.5, single takes), the K=0 texture
digits being rewritten (agreement 0.16-0.22 vs a 0.21-0.29 baseline), and the argument that only the start carries
the full latent.

Objections, strongest first:

- **The listener's "synthetic" tracked pitch flatness, and MFCC-to-Awata ran the wrong way.** After the pexp fix, EN
  takes moved *closer* to the Awata voice (40.7 → 29.8) and RU too (32.0 → 29.6), while the listener moved from "very
  synthetic" to "good/decent". So "closeness to the guide voice fits the ranking" (synthetic-voice doc) was
  falsified two docs later, and it was the main quantitative support for "timbre via the start". The remaining
  synthetic quality after pexp is of unknown size and unknown cause.
- **Flatness can ride the codes too, and nobody measured K=0 in-note motion.** In-note movement was measured for
  plain takes (13-17 c) and one K=2 cover (4.4 c), never for K=0 covers of a flat guide. Codes differ between a flat
  and a pexp guide on 98-99 % of frames (exact), with digit agreement 0.44 — a 200 ms window of a dead-flat tone is a
  different texture code from a moving one, and with cs=1.0 those hints act on all steps. If K=0 takes are as flat
  as K=2 takes, the flat line enters through the codes and idea 1 is wrong for the cue the listener actually named.
- **Single contrasts, no seeds.** One K=2 take vs one K=0 baseline; RU H3 (timbre reference) "no effect" was scored
  on melody only. Nothing here has a seed distribution for a voice measure.
- **Alternative explanation that fits all data:** the synthetic quality has (at least) two components, flat in-note
  pitch (carried by both channels; the codes' share unknown) and vocoder/voice colour (plausibly start-dominated at
  sigma 0.9 since 5 Hz codes cannot carry fine spectral detail). The doc collapses both into "the start".

Cheapest falsifiers (zero GPU, existing takes):

- Run `docs/research/sources/2026-12-21-guide-voice/probe/pitch_motion.py` on the K=0 cover takes of the flat guide
  (`exp_output/ace_ru_cover`, K=0 s1-s4; EN K=0 baseline in `ace_en_cover`/`final_v3`) next to K=1/K=2/K=3 of the same
  guide (EN cells exist: "E4 steady/piano, K=1/K=3"). If K=0 in-note motion is about 4 c like K=2, flatness comes
  through the codes.
- **Dose-response listening with takes that already exist:** EN K=1 vs K=2 vs K=3 of the same flat guide, same seeds,
  high-register lines only (where K=0 also hits notes, so melody is roughly equal). Idea 1 predicts a monotone rise
  in "synthetic" with K. No rise → the start is not the main channel. This is a cleaner test of idea 1 than A1,
  because the codes are held exactly constant and only the start dose changes.

## Idea 2: "two of six digits carry pitch voice-independently; they alias at 6/12 semitones, which explains ACE's K=0 note moves"

**Verdict: the descriptive half holds weakly; the explanatory half is wrong as stated.**

- **The explanation fails the project's own register data.** `ace_ru_cover/report.md` *Register analysis*: on the
  same guide, EN sings A3 and C4 at pitch while RU lifts them; and on the 8-line excerpt RU lifts the low notes
  "much less" (sung medians 57.1-60.1) than on the full song. Codes are local (200 ms, the doc's own point), so the
  low-note codes are the same in the excerpt and the full song and nearly the same across languages. A local code
  alias cannot explain a failure that depends on language and on song length. The register lift is a global prior
  (ACE's RU voice range, full-attention context), which code ambiguity at most permits.
- **"Two digits carry pitch" overstates and understates at once.** On the clean scales the full 6-digit code is
  distinct for 34-37 of 37 notes (scale_probe summaries), and only 1 pair aliases at 12 in the full code. So pitch
  (and register) *is* in the full code; the other four digits carry it too, they just also carry everything else,
  which is why their NMI is low on mixes. "Codes do not pin register" is therefore not shown; "digits 0+2 do not pin
  register" is.
- **Digit 0 is effectively one bit.** On the scales d0 is almost always 1 or 6 (a saturated tanh), a 6-semitone
  square wave. One bit cannot carry pitch class. Digits 0+2 take 8-17 values over 37 notes, and the alias histogram
  includes 1-semitone collisions (saw 9 pairs, vowel 12), 5 and 7 as well as 6 and 12. "Pins pitch class and
  half-octave" (route 1 bullet) is not what the table shows: a d0+d2 value covers ~3-5 notes, some a semitone apart.
- **"Voice-independent" is thin.** On the song, same notes with a different carrier agree on d0 only 0.41-0.53
  against a 0.25 timing-destroyed baseline; saw vs vowel scale agreement 0.89 is two synthetic tones, not two voices.
- **The decoder numbers are weaker than they read.** Leave-one-clip-out over 9 clips, 6 of which share the RU melody
  and timeline (orig, sine, flute, ps±2, t67) and one MIDI range of 55-69; the "53-69 % on ACE takes" is scored
  against the score, not the take's own f0, and the doc then says it matches "about the rate those takes follow the
  score", which nobody measured per frame. Indicative, as the report says; not a basis for a mask design.
- **The five anecdotes don't discriminate.** Bb3→E4, C4→F#4 (+6), D4→G4 (+5, not an alias), A3→A4, G3→G4 (+12).
  Octave lifts are what any register prior produces; with d0 a coin-flip bit, matching d0 by chance is 50 %.

Cheapest falsifier (CPU, ~15 min with the existing scripts): encode `ru_orig` pitch-shifted ±6 and ±12 (librosa, as
was done for ±1/±2) and compare full-code and d0/d2 agreement with the original. The alias claim predicts ±12
agreement near the 80 ms-delay level (d0 0.60) and far above ±1 (0.29-0.36). If ±12 is as low as +3 (0.03), the
codes do distinguish octaves in the song and the alias story is dead. Then tabulate *all* K=0 wrong notes (not the
five), and test whether the sung note shares the guide's d0+d2 more often than interval-matched chance.

## Idea 3: "a split guide or voiceless guide is a reliable training-free stand-in for an f0/timing adapter; if it wins, training is justified"

**Verdict: wrong as built, and the inference is a non-sequitur.**

- **The carrier is flat, so A1/A2 can lose for a reason unrelated to the adapter.** The listener's only confirmed
  lever is in-note pitch motion. A0 has it in both codes and start; A1 keeps it in the codes but replaces the start
  with a dead-flat sine (or a flute with a mechanical 15 c vibrato and no glides). A1 vs A0 is therefore timbre
  *and* pitch motion at once, in opposite directions. An adapter fed f0 would carry the real contour. Fix: render
  the carrier from **A0's own f0 contour and amplitude envelope** (extract f0 from the pexp60fixvib vocal stem with
  RMVPE/pyin, resynthesise a harmonic/vowel-like tone along it), so A0 vs A1 differs only in timbre.
- **A2 is already answered and its loss is guaranteed by design.** Sine guides gave recall 0.00 at K=0, flute 0.37,
  "la" 0.44; ACE takes its syllable plan from the guide. A2 has no word timing anywhere except the lyric text. The
  spike text says a loss on words "does weaken" the adapter, but word timing is exactly what the adapter adds
  (phoneme onsets) and A2 lacks. So A2 cannot weaken the adapter; it can only waste a cell. Drop it, or replace it
  by "carrier codes + carrier start" with an f0-matched, syllable-gated carrier (amplitude dips at our syllable
  onsets), which is the honest no-voice proxy.
- **Neither outcome justifies training.** If A1 wins, we have a training-free, commercial-clear pipeline (Awata is
  commercial-use, the carrier is ours): ship it; the adapter's marginal value (no aliasing, no carrier) is a separate
  claim with no evidence. If A1 loses through carrier leak, the spike says it "does not falsify the adapter". So the
  spike can confirm the *direction* (Awata out of the start helps) but never "commit to the training". What the
  adapter adds that A1 lacks is codes-free control of register and word timing; no arm tests that. The real
  uncertainty of the adapter (can a small control branch trained on a few hundred self-takes impose f0 on the
  **distilled 8-step turbo** model without hurting words and quality) is untouched; the doc should say so.
- **A1 is a mixed-source input ACE never saw in training.** Codes say "a voice singing words", the start says "a
  sine". The DiT may resolve the conflict either way per seed; expect high seed variance, which the two-seed listening
  cannot average.

## Idea 4: "pitch-limited LM codes (route 2) are a sharper training-free proxy"

**Verdict: weak, probably wrong in mechanism.**

- The mask constrains d0 (one bit) and d2; per the scale tables a d0+d2 value admits ~3-5 notes including semitone
  neighbours. That constrains melody less than the guide codes do today, and today's codes already need the start
  for register. The proxy is therefore *blunter*, not sharper.
- The four free digits also carry pitch (full codes are near-unique per note), so the LM can write a free-digit
  pattern for one note and masked digits for another: an off-distribution code the detokenizer never saw.
- Scale tables come from dry synthetic tones; on mixes the same-note different-carrier d0 agreement is ~0.5, so the
  table does not transfer to the LM's codes (which encode a full mix).
- Needs a node change (see code notes) and does nothing about word timing.

Cheapest falsifier (CPU, no node): for the RU score, compute for every 200 ms frame the candidate-note set implied by
the table for the score note's d0+d2 value, within MIDI 55-72. If the median set has ≥3 notes or contains a ±1
neighbour most of the time, the mask cannot pin the melody; drop the route before writing the node.

## Idea 5: the ranked plan (split guide → pitch-limited codes → score-to-code mapper → f0+phoneme adapter)

**Verdict: weak.** Steps 2 and 3 both live in the code channel and inherit its limits (and step 2 is likely dead per
idea 4). The mapper's labels "from our score where takes follow it" select the easy frames. The adapter estimate
(1-2 weeks) omits: training a control branch on a distilled turbo model (either train on base and hope it transfers,
or use a distillation-compatible objective); f0 extraction from separated ACE vocals (separation artefacts, octave
errors of RMVPE on breathy takes); overfitting to ACE's own melodic habits when the training melodies all come from
ACE (the adapter must follow *unusual* melodies, ours, which by construction are under-represented). MuseControlLite's
result is on Stable Audio Open with a large corpus, not a few hundred self-takes.

A better order, given what is cheap: (a) settle idea 1 with existing takes (dose-response, K=0 motion); (b) the
fixed spike below; (c) if "Awata out of the start" wins, ship the carrier pipeline and only then decide whether the
adapter's extra (register without a carrier, no aliasing) is worth 2+ weeks, via a 1-2 day adapter pilot on a few
hundred takes as the actual spike for training.

## Idea 6: the spike design (A0-A4, controls, melody gate, answers)

**Verdict: the structure is good; the listening is underpowered and the anchor tests the wrong cue.**

- **Power.** Two seeds per arm, one listener, one pass. 2/2 preferences happen by chance 25 % of the time; "majority
  by seed" is undefined with two seeds. The listener has said, this session, "I can't tell the difference between the
  3" and "that was one 3 s fragment, too early". Prior verdicts rest on single seed-4 pairs. Needed: at least 8
  forced-choice trials per comparison (e.g. 4 seeds × 2 excerpt positions), criterion ≥7/8 (p≈0.035); fewer arms per
  session so it stays under ~30 min.
- **The anchor validates the wrong discrimination.** Old flat guide vs A0 differs in pitch motion. Passing it shows
  the listener hears flatness, not that he can hear a timbre shift at equal motion, which is what A1/A3 change. Add a
  timbre anchor at equal motion: A0 K=2 vs A0 K=3 (more guide signal, same codes), or A0 vs A0 with
  `timbre_mode=guide` (Awata pushed into the timbre token). If he cannot call that, A1 vs A0 is uninterpretable.
- **Melody gate.** "Within A0's 4-seed range (0.883-0.980)" is a wide band from 4 samples; GigaAM recall moves 0.07
  between arms with identical phonemes and pitch (RU vowel-fix doc), so "recall not lower" is noise-gated; give it a
  tolerance or use skipped lines. DTW kappa penalises in-note motion (EN P1 doc), so an f0-matched carrier that
  restores motion will look worse on kappa for a good reason; gate on note hits, not kappa.
- **Metrics that move trivially.** Awata distance (noted in the doc). Also in-note motion: with a flat carrier it falls
  because the carrier is flat; with an f0-matched carrier it is inherited. Report it, but don't read it as naturalness.
- **Answers.** Answer 1's consequence ("commit to the no-voice route ... then the commercial rebuild of the code
  path") does not follow from A1 winning (A1 is already commercial-clear). Answer 4 (carrier timbre leak) should
  name its next step concretely: self-cover or f0-matched vowel carrier (below). Answer 5 should not falsify "remove
  the middle man" unless the timbre anchor passed.
- **A3/A4** add install/build risk inside an 8 h box; keep them behind A1. A3's reference (a separated vocal of an ACE
  plain take) carries separation artefacts into the conversion; use the cleanest-separating take and say so.

## Routes the spike and the plan missed

- **Self-cover (cheapest strong carrier).** Start from an A0 take's latent (ACE's own voice, natural motion, our notes,
  our word timing), codes from the Awata guide or from the take itself, K=2. Removes Awata from the start with a
  voice-like, non-synthetic carrier; zero code, takes exist. This is idea 11 of the synthetic-voice doc and is the
  natural next step for answer 4; it should be an arm now. Risk: drift accumulation and note errors of the take
  (A0 note hits 0.88-0.98); measure against the score, not the take.
- **Timbre token with ACE's own voice at K=2.** Idea 1 ("cheapest first") of the synthetic-voice doc, never scored for
  naturalness (H3 was K=0, melody only). `timbre_mode=reference` with an ACE plain vocal; zero code.
- **K schedule.** K=1 (4.5 % signal) on the pexp guide; K=1 lost melody on the old steady guide but the register fix
  might hold with pexp guides. And **cs < 1 with K=2** (e.g. 0.75: last 2 steps without hints), untested for voice.
- **Low-note-only start.** The register problem is notes below E4 in RU. A start that is the guide latent only where
  needed (e.g. the self-cover take elsewhere) keeps Awata out of most of the song. Mixed sources at one sigma are
  coherent; mixed sigmas are not.
- **Smoothed guide latent** (idea 7 of the synthetic-voice doc): temporal low-pass of the latent before noising
  removes fine detail while keeping register; zero code.
- **Hints as the start.** Dismissed on cosine 0.23-0.26, but upstream uses exactly this when codes are given without
  audio. The cosine shows hints are not reconstructions, not that a sigma-0.9 start from them fails. One GPU take
  settles it, and it is the only no-carrier route that needs no training.

## Concrete changes to the spike

1. Before any GPU: CPU probes for ideas 1, 2, 4 (K=0 in-note motion on existing takes; ±6/±12 shift encode; mask
   candidate-set size). Each can kill an idea in under an hour.
2. A dose-response listening session on existing EN K=1/K=2/K=3 takes (high lines) as the first listening, doubling
   as the timbre anchor.
3. Rebuild the A1 carrier from A0's extracted f0 and envelope (vowel-like harmonic tone; optional syllable-onset dips),
   keep the existing flat sine only as a secondary "flat carrier" arm to measure the flatness effect itself.
4. Make it a 2×2 on {codes: Awata, carrier} × {start: Awata, carrier} with the f0-matched carrier; A0 and A1 are two
   cells, the missing cell (carrier codes + Awata start) is the one that attributes the effect to the start.
5. Drop A2 as specified; add self-cover and timbre-token-at-K=2 arms (zero code, cheaper than A3/A4).
6. Listening: ≥8 forced-choice trials per comparison, criterion ≥7/8, at most ~3 comparisons per session, timbre
   anchor plus duplicate check, 40 s excerpts on the low-note verse (where the start matters).
7. Rewrite the reframed conclusion: the spike tests "does removing Awata from the start help"; it cannot justify
   adapter training. Training needs its own pilot.
