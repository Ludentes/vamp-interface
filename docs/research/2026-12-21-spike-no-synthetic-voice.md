---
status: live
topic: music-generation
---

# Spike: does ACE sound less synthetic when it never hears the synthetic singer?

Kirill, 2026-12-21: "Let's start with non sellable. We need to test it. Make sure the results are actually better.
Then commit to the training. So let's build the spike. Then the non comm pipeline. Then fix it to make it
commercially viable again."

Sequence this spike opens: spike (this doc) → non-commercial pipeline for the winning arm → commercial rebuild
(replace each non-commercial part, e.g. the score-to-code mapper or f0 adapter from
`2026-12-21-ace-direct-conditioning.md`, or a commercial-clear SVC). Electro-swing keeps GPU priority; the GPU arms
run when it is done.

## The four fields

- **Question:** at equal melody and words, do K=2 covers of the Russian main song sound less synthetic to a blind
  listener when no synthetic singing voice reaches ACE?
- **Time-box:** 8 working hours of agent time (about 2 of them GPU), plus one listening session.
- **What each answer changes:** see *Answers, enumerated*.
- **Could falsify:** the "remove the middle man" direction and every training item behind it (score-to-code mapper,
  pitch-limited codes, f0 adapter), and P3 (SVC into ACE's voice).

## Arms (Russian, v3b_ru_c1f, K=2, cover strength 1.0, capA_dry, acute lyrics, seeds 1–4)

Non-commercial components are allowed in this spike only.

- **A0, control:** the adopted guide, Awata pexp60fixvib, for codes and noised start (production cell; takes exist).
- **A1, split guide:** codes from the Awata guide, noised start from a voiceless render of the same notes (sine or
  flute, already rendered for the RU cover work). ACE gets pitch and octaves, never Awata's timbre in its start.
- **A2, voiceless guide:** codes and noised start both from the voiceless render. Words come only from the lyrics.
- **A3, converted guide:** the Awata guide converted by the best-sounding singing voice conversion available, licence
  ignored for now (candidates: SoulX-Singer-SVC, Seed-VC, Vevo1.5, YingMusic), toward ACE's own plain voice
  (reference: separated vocal of an ACE plain take of this song). Then a normal K=2 cover.

## Control and its arrangement

The failure mode is a confident "sounds better" that is listener noise. So:

- **Blind, shuffled clips, same seed per comparison, same 40 s excerpt (first verse + chorus), loudness-matched.**
- **Duplicate check:** one pair is A0 against A0 with a different seed. If the listener reports a clear difference
  there, the listening cannot separate arms and the answer is "could not tell".
- **Known-different check:** one pair is A0 against an ACE plain take (no guide), which the listener has already
  called less synthetic. If that pair is not called, same conclusion.
- **Measured alongside, not instead:** note hits (score-note medians within 50 c), kappa, GigaAM recall, skipped
  lines, ringing, in-note motion and vibrato, distance to the Awata voice. An arm "keeps melody and words" if its
  median note hits are within 0.03 of A0 and recall is not lower.

## Answers, enumerated (before the run)

1. **A1 or A2 less synthetic and keeps melody and words.** Commit to the no-voice route: non-commercial pipeline
   next, then the commercial rebuild of the code path (pitch-limited codes, then the score-to-code mapper). Awata
   stays only as a performance model.
2. **A1 or A2 less synthetic but loses notes or words** (octave slips, recall drop). The direction holds; training
   goes to pitch pinning first (pitch-limited codes, f0 adapter).
3. **Only A3 is less synthetic.** The timbre is the problem but codes from a voice are needed: next is a commercial
   SVC (SoulX-Singer-SVC, Apache-2.0) or our own; the mapper/adapter training is not started.
4. **No arm less synthetic than A0** (with both controls passing). The synthetic sound is not coming from the guide
   voice: "remove the middle man" and P3 are falsified for this purpose; look at ACE itself (caption, K, steps,
   reference voice).
5. **Could not tell:** the duplicate or known-different check fails. No training commitment; redo with longer
   excerpts or more listeners.
6. **Could not find out:** an arm cannot be built (codes from one audio and noised start from another not
   supported in our ComfyUI path without more than a throwaway node change; no SVC runs on this machine; GPU not
   available inside the time-box). Record which arm and why; the others still answer.
7. **Mixed by seed** (an arm wins on some seeds and loses on others, no majority). Treated as answer 5 for the
   commitment, with the per-seed result recorded.

## What the spike ships

Nothing. Any node change or script is throwaway, archived in `exp_output/spike_no_voice/`.
