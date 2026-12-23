---
status: live
topic: music-generation
---

# Product idea: an interactive music-theory playground built on the composing pipeline

Kirill, 2026-12-22 (captured verbatim in spirit): one obvious product is step-by-step composing that gives the user
control and encourages theory study, the classic composing process. A better idea is an interactive study guide.
"I've had tons of trouble understanding syncopation. I still don't know what a dominant chord is despite reading all
the music theory books. What I need is a playground. Change one thing and hear the difference. Not just a chord. A
whole composition. Imagine we follow the pipeline, explain every choice, let the user make them, and at every point
can produce every intermediary and final result."

Status: an idea, not designed. Next steps are a prior-art scan, then brainstorming. Nothing below has been decided.

## Why our pipeline fits (first notes)

- **Every stage is already an explicit, logged decision with a reason.** The staged composer runs form and lines,
  key, the chord grammar (functions, cadences, colour chords), melody (stress fit, tessitura, refrains), rhythm and
  feel (weak beats, swing ratio, syncopation), texture (pattern engine: walking bass, comping, riff, kit), then the
  sung guide (Awata) and the ACE cover. Each stage writes an artefact: the score JSON, ABC, MIDI, stems, guide audio,
  cover. That is the "every intermediary at every point" Kirill describes.
- **Two render speeds.**
  - Instant: the symbolic render (piano and synthetic kit) on the CPU in seconds, which is enough for pure A/B
    listening.
  - Final: the sung guide plus an ACE cover, about a minute on the GPU, for "now make it a real song".
- **A/B is the lesson.** Change one decision and keep the seed and everything else, then play both. Our spikes already
  work this way (one factor, seed-matched); a seed-matched ACE re-make reproduced bit-identical audio.
- **Each concept becomes an intervention on a whole song.**
  - Syncopation: move the melody's or the comping's accents off the beat (the weak-beat support and the feel's swing
    ratio), then hear the same tune straight, swung and syncopated.
  - Dominant chord: replace V7 before I with IV, or remove it, or make it a tritone substitute. Hear the pull and the
    release, and see the leading tone and the 7th resolve.
- **The explanation layer.** An LLM explains each choice in context, grounded in our style handbook and music21's
  analysis (Roman numerals and functions). The user can overrule any choice, and the pipeline's checks say what the
  overrule breaks (a stress on a weak beat, a voice-leading clash, a cadence that does not close).

## Known limits to design around

- **Change one thing at the ACE layer and many things change.** ACE varies across seeds, so the pure A/B belongs at
  the symbolic and guide layers. The ACE layer is for hearing the result as a song, seed-matched.
- **ACE's word and band problems** (`2026-12-22-ace-cover-input-math.md`) limit the "final song" step for band
  styles today.
- **Licences:** ACE-Step 1.5 MIT. Awata: its author allows commercial use, but its vocoder and part of its training
  data do not (corrected 2026-12-23, `docs/research/2026-12-23-rights-check-pipeline-output.md`). Oktyabrina still needs its author's permission.

## Prior art (2026-12-22, `2026-12-22-theory-playground-prior-art.md`)

- **Closest tools:**
  - Hooktheory Hookpad: whole-song lead sheet with a band render, but it does not explain your own choices or what an
    overrule breaks, and nothing is sung.
  - ComposeOn Academy (arXiv 2502.15255): a novice prototype that extends a melody and explains at three levels, from
    an N=10 study.
  - Ableton Learning Music: the best "change one thing, hear it" teaching, but only on loops.
- **Nearest symbols-to-song path:** Suno Studio 2.0, with no teaching layer.
- **The gap:** no tool treats the whole composing chain as the thing to study, with each decision explained, overruled,
  checked and rendered, and seed-matched one-factor contrasts on a full, sung song.
- **Lessons:**
  - Contrasting cases (hear A and B first, then the explanation) have research support.
  - LLM theory answers are unreliable (best 75 % on exam questions), so explanations must be grounded in our logs and
    music21 analysis.
  - A nine-stage pipeline needs a one-concept entry point.
  - The evidence for learning gains is thin.

## Decisions

- **Audience (Kirill, 2026-12-22):** both a tool for Kirill as the learner and a product, but no selling at the start.
  The first version must be something other people can play with too, so it needs to run without Kirill's machine
  and without our setup knowledge.
- **What plays live (Kirill, 2026-12-22): option 3.** The first version renders the score and the sung guide live, on
  an ordinary server in seconds, so the A/B is exact (only the one change differs). Full ACE songs come later as
  renders on request through a GPU queue. Until then, pre-made ACE examples cover a few fixed contrasts. Rejected:
  ACE for every change in v1 (rented GPU, 1–2 min a render, and take-to-take variance muddies the A/B).

## Open

- Prior art (done, see above) — originally to check: interactive theory and composing tools (for example Hooktheory/Hookpad,
  Ableton's Learning Music, musictheory.net), and what they do not do (a whole composition, every stage explained and
  editable, a sung result).
- Who it is for first (Kirill as the learner, or a sellable product), and the medium (web app, notebook, ComfyUI).
- How it relates to the songfirst repo (public, makers) and its Phase B.
