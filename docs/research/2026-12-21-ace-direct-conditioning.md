---
status: live
topic: music-generation
---

# Score straight into ACE: the conditioning path, what the melody codes carry, and three routes

Kirill, 2026-12-21: "We are scatter gathering again. VoiceBank - music - ACE. Why not remove the middle man?" Today the
score is sung by a DiffSinger voicebank (OpenUtau), ACE-Step 1.5 covers that audio (codes from the guide, noised start
K=2, cover strength 1.0), and the synthetic timbre rides along. This doc maps how ACE is conditioned, measures what its
5 Hz codes carry (CPU probe), and ranks the routes that drop the synthetic voice. Archive: `exp_output/ace_direct/`
(`report.md`, `progress.md`, scripts, results; audio and code files git-ignored). Sources:
`docs/research/sources/2026-12-21-ace-direct-conditioning/` (fetch log committed); upstream code read in the local clone
`docs/research/sources/2026-12-20-music-pipeline-arch/repos/ACE-Step-1.5/` at 2e59c9d.

## How ACE-Step 1.5 is conditioned

Shapes for one song of T latent frames (25 Hz). ComfyUI: `comfy/ldm/ace/ace_step15.py`, `comfy/model_base.py`
(`ACEStep15.extra_conds`), `comfy/text_encoders/ace15.py`. Upstream: `acestep/models/turbo/modeling_acestep_v15_turbo.py`.

- **Audio to latent.** A 1D Oobleck VAE (strides 2·4·4·6·10 = 1920) maps 48 kHz stereo to 64-d at 25 Hz. Its posterior
  is almost deterministic (mean std 0.0003 on our clips; a sampled encode and the mean give the same code 99.5-100 %).
- **Latent to 5 Hz codes.** `AceStepAudioTokenizer`: Linear 64→2048; an attention pooler (2 layers plus a learned
  token) over **each 5-frame window on its own**; a one-level FSQ (Linear 2048→6, tanh clamp, levels 8,8,8,5,5,5) gives
  one index 0..63,999 per 200 ms, about 16 bits, 80 bit/s; Linear 6→2048 back. Codes are local: a code sees only its
  own 200 ms. There is no pitch head and no voice factor.
- **Codes to hints.** `AudioTokenDetokenizer` (2 layers, 5 learned position tokens) expands each code to 5 frames of
  64-d "LM hints". Hints have a latent's shape but are not a reconstruction of it (cos 0.23-0.26 with the clip's own
  latent, R² below 0).
- **Who writes codes.** In text2music the 5 Hz LM writes them as tokens `<|audio_code_N|>` (id 151669+N), 5 per second,
  from caption, lyrics and a YAML plan (`generate_audio_codes`, `ace15.py:160`). In cover mode the tokenizer writes
  them from the guide latent. Upstream also takes user codes as a string (`audio_codes`; `convert_src_audio_to_codes`
  and `_decode_audio_codes_to_latents` in `handler/audio_codes.py`); ComfyUI takes a code list in the conditioning
  when no reference audio is set. The README's description: codes hold "melody, rhythm, chords, orchestration, some
  timbre".
- **DiT input.** `[source 64 | chunk mask 64]` concatenated with the noisy target (64) = 192 channels at 25 Hz,
  patchified to 12.5 Hz, 24 layers (2048 wide, alternating sliding-window 128 and full attention). Source = hints
  (cover), silence latent (text2music and the non-cover steps), or a raw latent (`is_covers` false).
- **Words.** Lyrics pass through the Qwen3-0.6B **embedding layer only** (layer 0, 1024-d), an 8-layer lyric encoder,
  and cross-attention in every DiT layer. No phonemes, durations or alignment input; the DiT aligns words itself. Word
  timing can only be imposed through the source (codes) or the noised start.
- **Voice.** The timbre encoder turns a 30 s reference latent [750,64] into one token, packed with the lyric tokens and
  the caption embedding. Our node feeds silence; the caption sets the voice.
- **Cover strength s.** The first int(N·s) steps see the hints, the rest see silence (upstream `audio_cover_strength`,
  mirrored by `ace_cover_control/cover_core.py`).
- **Noised start K.** x_t = t·noise + (1−t)·src at the schedule step K, earlier steps skipped. We pass **the guide's VAE
  latent** as src (KSamplerAdvanced). That is the only path by which the guide's full acoustic latent (timbre, room,
  flat pitch line) reaches the output; at K=0 the guide reaches ACE only through 16 bits per 200 ms. Upstream with
  user codes instead renoises the detokenized hints (`conditioning_target.py`), which our numbers say is an
  off-distribution start.

## What the codes carry (CPU probe)

Method: ACE's own VAE encoder and tokenizer, weights read from our AIO checkpoint, run on CPU
(`exp_output/ace_direct/scripts/encode_codes.py`); 31 clips on one timeline; comparisons per code frame
(`analyse_codes.py`, `results/codes_probe.md`) and on chromatic test scales (`make_scale.py`, `analyse_scale.py`,
`results/scale_probe.md`). Single takes, a few seeds: indicative.

- **Exact codes almost never repeat** across different audio: sung frames 0-3 %, even between two ACE seeds of one
  cover (4 %) or a flat vs humanised pitch line (1-2 %). A code is a fine fingerprint of 200 ms of the mix.
- **Two digits carry pitch, independent of voice.** Normalised mutual information with the sung MIDI note: digit 0
  0.28, digit 2 0.20, the other four 0.02-0.04. Leave-one-clip-out MIDI decoding: 48 % from digits 0+2, 18 % from the
  other four (majority 14 %). A decoder trained only on Awata, sine and flute guides reads our score from ACE-voiced
  takes at 53-69 % exact (RU K=0 53-57 %, EN K=1-3 65-69 %), about the rate those takes follow the score. Transposing +3 semitones drops digit-0 agreement
  to 0.03-0.04 (timing-destroyed baseline 0.25); an 80 ms delay keeps it (0.60).
- **The pitch code aliases at 6 and 12 semitones.** On clean scales digit 0 is a near-binary cycle with a 6-semitone
  period (high on C, C#, D and F#, G, G#; low on D#, E, F and A, Bb, B), the same for a saw and a vowel-like tone
  (agreement 0.89). Digits 0+2 take only 8-17 distinct values over 37 notes; identical pairs cluster at 6, 12, 18 and
  24 semitones; for the vowel tone even the full 6-digit code repeats at 12 and 24. This matches what ACE does with
  codes alone (K=0, `exp_output/ace_ru_cover/report.md`): Bb3 → E4 (+6), C4 → F#4 (+6), D4 → G4 (+5), A3 → A4 and
  G3 → G4 (+12). **The codes do not pin the register; ACE resolves the alias toward the range it likes.** That is why
  the noised start was needed for low notes.
- **The other four digits are mix texture: voice, words, accompaniment, onsets.** Words vs "la" on the same notes,
  flute and sine all change them; so does removing the piano (mix vs dry vocal: digit 2 also drops, so harmony is
  in there too) and an 80 ms shift. ACE's K=0 takes regenerate these digits in their own way (agreement with the guide
  0.16-0.22, below the 0.21-0.29 baseline), i.e. what ACE writes back is not Awata's texture.
- **Where the timbre copy comes from.** The codes path carries Awata's pitch class and some texture, but at K=0 ACE
  rewrites the texture digits and the earlier MFCC check found K=0 takes farther from the guide voice (37.5) than K=2
  (31.4). The copy rides on the noised start: the guide's VAE latent, kept at roughly 10 % signal, carries timbre and
  the flat in-note pitch line. ACE's audio encoder is the source only in that sense: the full latent, not the codes.

## Route 1: score to ACE conditioning, no audio guide

Feasible in principle, because codes are local, timed 1:1 with 200 ms, and accepted as a list by both ComfyUI and
upstream. Three ways to build them:

- **Melody-constrained LM decoding (no training).** The 5 Hz LM already writes words, structure and accompaniment in
  ACE's own voice. Mask its logits per frame to codes whose pitch digits match the score note at that frame (a table
  of digit values per pitch, from ACE's own takes or test scales). Upstream already has an FSM logits processor
  (`acestep/constrained_logits_processor.py`) that enforces the metadata format and masks the code phase to valid code
  tokens; ours would add a per-frame mask, as a node around `ace15.py`'s sampling loop.
  Limits: the pitch digits alias at 6/12 semitones, so this pins pitch class and half-octave, not register, and it
  leaves word timing to the LM.
- **A small score-to-code mapper.** Input per 200 ms: score note and its position in the note, phoneme, chord; output
  the 6 digits. Training pairs come free from ACE's own takes tokenized on CPU or GPU (hundreds exist locally, more in
  minutes); labels from our score where takes follow it (covers) or from transcription (f0 plus word timing).
  Removes the voicebank from the codes path; same register limit as above, since the channel is the same.
- **Hybrid codes (tensor surgery).** Digits 0+2 from the guide, the other four from an ACE-voiced take of the same
  song. The 6→2048 projection is linear, so mixing digits is well defined. Cheap, but the texture digits also hold the
  words, so expect lyric loss unless the donor take sings the same words in time.

Verdict: removes the voicebank from the codes, but **codes alone cannot fix register**; every Route-1 variant needs
either a register-pinning start (below) or Route 3.

## Route 2: voicebank internals into ACE

No direct path. DiffSinger's mel is the voice itself (mapping it into ACE's latent would need a learned translator and
would carry the timbre), and ACE has no input for phoneme durations, f0 or variance curves. What the voicebank can
give without its audio is a **performance**: phoneme timing from its duration model, an expressive f0 from its pitch
model (pexp, vibrato), energy and breath curves. Those are the inputs a Route-1 mapper or a Route-3 adapter needs.
So Route 2 becomes "the voicebank as a performance model, not a singer"; its sound never reaches ACE.

## Route 3: train an adapter on f0 and phoneme timing

- **What exists.** ACE-Step 1.5 has no melody adapter; its edit tasks (repaint, lego, extract, complete; base model
  only for the last three) all take audio. ACE 1.0's paper mentions ControlNet-style lyric2vocal/singing2accompaniment;
  nothing for 1.5. Melody-conditioned diffusion work: Music ControlNet (chroma melody, dynamics, rhythm), the DiT +
  ControlNet with top-k CQT melody (2410.05151), MuseControlLite (decoupled cross-attention with RoPE, 85 M trainable
  parameters, beats a 572 M ControlNet on melody accuracy; MIT code on Stable Audio Open), JASCO (chords/melody,
  weights CC-BY-NC, not usable). No community melody LoRA for ACE 1.5 found.
- **Design that fits ACE.** A zero-initialised projection of per-frame features (f0 in cents, voiced flag, note onset,
  phoneme or syllable onset) at 25 Hz added after `proj_in` (or MuseControlLite-style extra cross-attention with RoPE),
  plus a LoRA on the DiT. The official trainer builds `context_latents` from `src_latents`, so cover-style training
  pairs are a small change (`preprocess_context.py`).
- **Data and licence.** Self-generated: ACE plain takes in the target voice (commercial use allowed by the model card,
  MIT code), f0 by an MIT extractor (RMVPE or torchcrepe), word timing by alignment. No third-party singing data, so
  sellable. Compute: a few hundred to a few thousand 30-60 s takes (minutes each batch on the 5090), training hours on
  the 5090; engineering 1-2 weeks including the node. f0 carries register directly, so this is the route that fixes
  pitch without any guide audio.

## Ranking and the cheapest first test

1. **Split the guide (no code, about 30 min GPU).** Keep the Awata guide for the codes (words and pitch digits) but take
   the noised-start latent from a voiceless render of the same notes: the existing sine and flute guides for RU s1 l8,
   or a saw/vowel synth or piano melody line rendered from the score. KSamplerAdvanced already takes any latent, so only
   the driver changes. Arms on the 8-line RU excerpt and the EN main song, 4 seeds: K=2 Awata latent (today), K=2 sine,
   K=2 flute/saw, K=0. Measure note hits on the low notes, recall, MFCC distance to Awata, in-note movement, and listen.
   If the low notes hold and the voice moves away from Awata, the voicebank's sound no longer reaches ACE's latent.
   Risk: the synth timbre leaks instead (try K=1, or a softer vowel-like synth).
2. **Melody-constrained LM codes (own node, about a day).** With test 1's voiceless start, this removes the voicebank
   entirely: score → synth render (start) + LM codes masked by the score's pitch digits. Gate: kappa, recall, register
   hits.
3. **Score-to-code mapper (2-3 days)** if constrained decoding loses words or timing.
4. **f0 + phoneme adapter (1-2 weeks)**, the principled end state: no audio guide and no aliasing, and the voicebank (or
   any f0 model) supplies only the performance curves.

Not recommended: noised start from detokenized hints (off-distribution, per the hint check); VAE-decoding hints as an
audition (meaningless for the same reason); JASCO or other NC-weight models.

All components above are commercial-clear (ACE-Step 1.5 MIT with commercial outputs, Awata commercial-use licence,
our own synth renders and scores, MIT f0 extractors); Oktyabrina and Daisuke still need permission.
