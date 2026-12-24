# The number guide: plan

**Goal:** a mathematical guide that follows the word «флешки» from written notes to finished sound and back through training.
**Spec:** `docs/superpowers/specs/2026-12-24-number-guide-outline.md`.
**Where:** chapters in `docs/number-guide/`, trace scripts in `scripts/number_guide/`, tensors in `exp_output/number_guide/`
(git-ignored; a small JSON of the quoted numbers is committed).

## The word, in numbers we already have

Line 1, 132 bpm. «флеш» = G4 (MIDI 67), written 13.044 beats in, 1.59 beats long; «ки» = F#4 (66), 1 beat. The vowel «э» starts at
5.929 s, exactly on its note; «ф» starts 0.13 s earlier. The word lasts about 1.3 s: about 33 of ACE's latent frames, or 6 to 7 codes.

## Order of work

1. **Sources.** Read and save the papers and training code for the parts we have no notes on: the audio VAE, the vocoder, finite scalar
   quantisation, flow matching, turbo distillation, ACE-Step 1.5's own report and trainer, LoRA, and each judge. Output: a source card each.
2. **Trace.** Re-run take `chiA_s6` with hooks and save, for the word's time span: guide singer inputs and outputs, mix spectrum, VAE
   latent, codes and digits, text tokens, the generator's state at each of the 5 steps, one layer's attention, the decoded audio, and
   every judge's reading. **Check:** the traced run must reproduce the saved take, or the numbers describe a different song.
3. **Pilot chapter: the generator.** The hardest chapter and the heart of the guide, forward and backward, including LoRA on one real
   matrix. **Gate: Kirill reads it and says whether level, length and tone are right.** Nothing else is written before that.
4. **Forward chapters,** in path order: score, guide singer, band and mix, VAE, codes, words and caption, judges.
5. **Backward chapters:** chain rule on a real layer, each network's loss, where the gradient stops, what can stand in for it.
6. **Driving and improving:** one table of every control with its measured effect, and a ranked list of ideas and training options.
7. **Front page:** a map of the whole path, a symbol table, and a glossary of musical and machine-learning terms.

## Examples and diagrams (Kirill, 2026-12-24: "Let's make sure to have examples, diagrams, etc")

Every chapter must have all of these; the reviewer checks for them:

- **A "you are here" map:** the whole path with this station lit, and the shapes going in and out.
- **A diagram of the operation itself:** blocks and arrows with real shapes on every arrow.
- **A picture of the real data for «флешки»,** drawn from the trace: waveform, spectrum, pitch line against the written notes, the 64
  latent rows, the code digits, the attention map from sound to lyric letters, the state after each generator step.
- **Actual vectors from the networks** (Kirill, 2026-12-24: "I want real numbers. Down to actual vectors from networks if possible"): printed
  slices of the real tensors with their indices (which frame, channel, layer, head), enough to redo the step by hand; the full tensors
  stay in the trace files, whose paths are given.
- **A toy example small enough to do by hand** (2x2 or 3x3 numbers), then the same operation with the real numbers.
- **A before/after example of the control:** what changes when we turn it, from runs we have already measured. Sound clips are named by path, as audio
  stays out of git.
- **For training:** a diagram with the forward arrows and the gradient arrows, and one hand-worked update step.

Diagrams of structure are Mermaid (text, easy to change). Pictures of data are made by scripts in `scripts/number_guide/` from the saved
trace, so they are redrawn when the trace changes. Every figure has a caption saying what to notice.

## Checks

- A script recomputes every worked number in a chapter from the saved trace and fails if the text disagrees.
- Every claim about how a network was trained names a source. Anything we infer is marked as inferred.
- Each chapter gets a fresh reviewer: one pass on the maths against the code, one pass as the reader (undefined terms, skipped steps).
- LoRA and training results are labelled as designs until we have run them. The guide itself trains nothing.

## Risks

- **Trace may not reproduce the take** bit for bit on the GPU: then state the difference and trace a new take, kept as the reference.
- **Turbo distillation may be undocumented:** then say so, and explain what the released trainer does instead.
- **Going stale:** a setting changes, the numbers do not. The check script reruns from a new trace.

## Audit of every chapter

Kirill, 2026-12-24: "We have /audit-writeup skill. Let's use something similar". Each chapter goes through these passes, adapted from that skill for a teaching text:

1. **Maths against code** and **a reader's read**, on the first draft, by two fresh reviewers.
2. **Citation check:** does each source say what we say it says? Which general claims need a source or have counter-evidence?
3. **Rework**, once, with all three reports. Every load-bearing claim gets a row in `docs/number-guide/claims.md`: a stable label (no numbers that shift), the claim, its status
   (measured / from a source / inferred / guess), the evidence, and what would prove it wrong. A hedge in the table must also stand in the chapter's own sentence.
4. **Adversarial review** of the reworked chapter and its claims, by a reviewer who has not seen the earlier reports: solid, soft, overstated, understated or circular.
5. **Triage:** must fix before Kirill reads; fix by hedging; defer with a note. The number checker runs again at the end.

## The parameter book

Kirill, 2026-12-24: "We need a book of all parameters - where they come from, what they affect, how to use them." It replaces the planned controls table. File: `docs/number-guide/parameters.md`.

- **Scope:** every setting we can turn, along the path: score and style profile, guide singer, band and mix, sound to latent, codes, words and caption, generator, latent to sound,
  final loudness, judges and their thresholds, seeds; and training (LoRA). Also settings the models have that we never touch, marked as such.
- **One entry:** name; plain meaning; where it is set (file and line) and who chose the value (model authors, ComfyUI, us, a test); our value; allowed range; what it changes in the sound; what else it
  moves with it; evidence (our test with its number, a paper, or none); how to use it: when to turn it up or down, and the sign that it went too far.
- **Status:** tested by us / known from the authors / inferred / never tried. "Never tried" is as useful as the rest: it is the list of possible improvements.
- **Kept true by a script:** the values are checked against the code and the recipe, so the book cannot quietly go out of date.
- **Start page:** "I hear this problem, which knob?" (lost word, dull voice, wrong notes, too close to the guide, clicks, band too loud).
- The chapters link to the book and do not repeat it. The production recipe stays the only source for run settings; the book explains them.

## Place in the interactive guide

Kirill, 2026-12-24: the full vector "voyage" stays a separate document and comes first. Later the interactive music guide gets an "under the hood" part for LLM enthusiasts with a computer science or maths background, made from it: one guide. So each chapter should also say where
the same idea appears in LLMs, in one or two sentences, and keep its examples small enough to become interactive. Details: `docs/music-backlog.md`, *One guide, with an "under the hood" part*.
