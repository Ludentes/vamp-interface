# The number guide: how a song travels through our pipeline as numbers (outline, brainstorm stage)

Kirill, 2026-12-24: "I want a number guide. A path of a tensor/vector so to say. A long mathematical explanation how we
produce music involving every neural network and every math operation with rationale, logic, musical terms as well as
potential for improvement, driving, control and training. Also backward (training) propagation logic. LoRA capability."
Asked to brainstorm first, then plan, then write. Status: reader and the one-word path agreed by Kirill (2026-12-24); plan in
`docs/superpowers/plans/2026-12-24-number-guide.md`.

## Proposed idea: follow one sung word

Take one real bar of our Russian jazz song and follow it from the written note to the finished sound. At every station the
guide shows the real tensor from a real run: its shape, a few actual values, and what changed. Theory hangs on that thread.

## Every station answers the same questions

- **What it is in music:** pitch, onset, vowel, swing, timbre.
- **What comes in and goes out:** shape, rate, units, real values.
- **The operation:** equation, then the same equation with our numbers in it.
- **Why it is built this way,** and what it loses.
- **Forward control:** what we can turn today, and what we measured when we turned it.
- **Backward:** which loss trained it, how the gradient flows through it, where the gradient stops.
- **Training it ourselves:** full, fine-tune, LoRA or not at all; data, licence.
- **Improvement ideas,** each marked measured, inferred or guess.

## The path

Parameter counts marked * were read from our checkpoint file on 2026-12-24.

1. **Score.** Notes, chords, swing and stress as numbers; beats to seconds, semitones to Hz. Rules, no network.
2. **Guide singer** (DiffSinger bank CHiAKi): phonemes, then the linguistic, duration, pitch, variance and acoustic networks,
   then the vocoder. The acoustic model is itself a small flow model, so the core idea appears here first, in small.
3. **Band and mix.** Sampled piano and kit, short-time Fourier transform, carving the band under the voice, levels. Plain
   signal processing, no network.
4. **Audio to latent.** ACE's VAE encoder (84 M*): waveform to 64 numbers, 25 times a second.
5. **Latent to codes and back.** Tokenizer (105 M*) and detokenizer (105 M*): finite scalar quantisation, one of 64,000 codes
   per 200 ms. Which digits carry pitch.
6. **Words and caption.** Qwen3 0.6B text encoder (596 M*) and ACE's condition encoder (608 M*).
7. **The generator.** The 24-layer diffusion transformer (1,575 M*): flow matching, the noised start, five Euler steps,
   self-attention, cross-attention to the lyrics, and one full attention head worked by hand.
8. **Latent to audio.** VAE decoder (84 M*).
9. **The judges.** Voice separation, pitch tracking, two speech recognisers, the taste models; how eight seeds become one take.
10. **Not used today:** ACE's language model (1,854 M* in the file, switched off), and what it could do for us.

## The way back: training

- Chain rule through one layer with real shapes; what the optimiser stores.
- Each network's own loss: flow matching for the generator and the acoustic model, reconstruction and adversarial losses for
  the VAE and vocoder, the straight-through trick for the codes, distillation for the 8-step turbo model.
- **LoRA:** the low-rank update, rank and alpha, which matrices take it, the parameter count for our generator, a small worked
  update, why a file can load at half strength, what a LoRA can and cannot change in a cover.
- **Where the gradient cannot pass:** score rules, the sampler, word error rate. What can stand in for it: ranking seeds,
  preference tuning, a differentiable proxy.
- A map of training options: effort, data, licence, and what each would fix.

## What we already have, and the gaps

- Have: `2026-12-22-ace-cover-input-math.md`, `2026-12-21-diffsinger-voicebank-architecture.md`,
  `2026-12-21-ace-direct-conditioning.md`, `2026-12-21-ace-lora-survey.md`, `docs/guides/ace-diagnostic-techniques.md`.
- Missing: the VAE and vocoder internals, the judges, the turbo distillation loss, the backward pass everywhere, and one traced
  run with saved tensors. Upstream papers and training code must be read and saved before those parts are written.

## Rules for the text

Every number comes from our files, a saved trace or a cited source. The worked numbers are produced by a script in the repo that
checks them, so the guide can be regenerated when a voice or setting changes. One file per station, no numbered headings.

## Decisions

- **Reader: Kirill** (agreed). Codes, knows what a matrix is; every machine-learning and musical term explained at first use.
- **One sung word, real traced numbers** (agreed). The word is «флешки» in line 1 of the Russian jazz, sung by CHiAKi, cover take
  `chiA_s6`. Why this word (my choice): two notes a semitone apart (G4, F#4), so a small pitch error is visible; it starts off the beat, so
  swing is visible; ф, ш and к live in the 3-8 kHz band where the drums used to bury the words; and it carries the hard «э» fix.
- **Form** (my choice): markdown with equations and figures in `docs/number-guide/`, in English. An interactive page can come later.
