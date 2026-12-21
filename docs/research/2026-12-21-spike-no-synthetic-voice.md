---
status: live
topic: music-generation
---

# Spike: does ACE sound less synthetic when it never hears the synthetic singer?

Kirill, 2026-12-21: "Let's start with non sellable. We need to test it. Make sure the results are actually better.
Then commit to the training. So let's build the spike. Then the non comm pipeline. Then fix it to make it
commercially viable again."

Clarified by Kirill the same day: "The whole idea of noncomercial pipeline is that we use it since it is ready off the
shelf." So the non-commercial arms use ready-made models as they are (no training); training happens only later, to
replace whichever non-commercial part wins with a commercial-clear one. A1/A2 need no training either.

Sequence this spike opens: spike (this doc) → non-commercial pipeline for the winning arm → commercial rebuild
(replace each non-commercial part, e.g. the score-to-code mapper or f0 adapter from
`2026-12-21-ace-direct-conditioning.md`, or a commercial-clear SVC). Electro-swing keeps GPU priority; the GPU arms
run when it is done.

## Measured results (2026-12-21; listening open)

Archive and full tables: `exp_output/spike_no_voice/report.md`, `results/arms_table.md`, `results/falsifiers.md`.

- **CPU falsifiers.** The flat in-note line rides the codes: K=0 covers of the flat guide are as flat as K=2 (5.4-5.9 c
  vs 4.8-5.1 c; plain ACE 13-17 c). The codes alias upward only: +6/+12 shifts keep d0+d2 at the 80 ms-delay ceiling,
  -12 does not; ACE's RU errors are all upward. A d0+d2 mask admits 3-4 notes per frame: route 2 (pitch-limited LM
  codes) is dropped.
- **Arms (note hits / recall / skipped lines, medians, seeds 1-4).** A0 0.938 / 0.853 / 0-5. Awata codes + f0-following
  carrier start 0.853 / 0.696 / 4-9; flat sine start 0.877 / 0.676; self-cover start 0.786 / 0.843 / 0-5; carrier codes
  0.66-0.68 / 0.43-0.49 / 4-15; ACE-voice timbre reference = A0; A0 at K=3 0.984 / 0.917 / 1 per seed, ringing 11.3 dB.
- **Reading.** Every start without Awata fails the melody gate on all seeds: Awata in the start holds register and
  words, and a voice-like carrier with A0's own f0 does not replace it. Awata distance follows the start, not the codes.
  The measurements point to answer 2 at best for the Awata-free starts (6 or 4 if heard as more synthetic), answer 5
  for the timbre token; A3/A4 were not built (paused). K=3 on the pexp guide is an unasked candidate improvement.
- **Listening:** three blind sessions of 3 comparisons x 8 forced-choice trials in
  `exp_output/music_symbolic/finals/mp3_spike_no_voice/`; session 1 holds the timbre anchor (K=3 vs K=2) and the
  duplicate check, which gate every other verdict.

## Revised after the adversarial review (2026-12-21)

Review: `exp_output/spike_no_voice/adversarial_review.md`. It supersedes parts of the sections below; where they
disagree, this section wins.

- **What the spike can answer:** "does taking Awata out of the noised start make covers less synthetic at equal
  melody and words?" It cannot justify training the adapter: if the split guide wins, that pipeline is already
  commercial-clear and can ship; if it loses to carrier leak, that does not count against an adapter. The training
  decision needs its own 1-2 day adapter pilot (which must also cover the 8-step turbo model, f0 from separated
  vocals, and over-fitting to ACE's own melodies).
- **Main flaw fixed:** the old sine/flute carriers are flat lines rendered from the score, while A0 has natural pitch
  motion, so A1/A2 would have measured flatness, not timbre. The carrier is now built from A0's extracted f0 and
  loudness envelope.
- **Weak premises, tested first on CPU:** idea 1 (synthetic sound enters via the start) rests on one MFCC contrast
  that moved the wrong way when the listener's verdict improved; idea 2's explanation (pitch-digit aliasing causes
  RU K=0 note moves) is likely wrong — the full code is distinct for 34-37 of 37 notes and EN keeps the same low notes,
  pointing at ACE's register prior. Pitch-limited codes (route 2) are likely blunter, not sharper.
- **Arms now:** a 2x2 of {codes from Awata / from the f0-following carrier} x {start from Awata / from the carrier};
  self-cover (start from an A0 ACE take: ACE's own voice on our notes and word timing); an ACE-voice timbre reference
  at K=2. A2 (voiceless everything) dropped: its word loss is certain (sine recall was 0.00). A3/A4 come after these.
- **Listening:** at least 8 blind forced-choice trials per comparison, pass at 7/8; at most about 3 comparisons per
  session. Timbre anchor at equal pitch motion: A0 at K=2 against K=3. The old flat-guide anchor tests flatness only.
- **Gates:** recall differences under about 0.07 are GigaAM noise; kappa penalises pitch motion, so note hits lead.
- **CPU falsifiers before any GPU arm:** in-note motion on existing K=0 takes; encode the guide shifted by ±6/±12
  semitones and compare code agreement; count candidate notes per frame for the RU score under digit 0+2.
- **Missed routes logged:** K=1; cover strength below 1 with K=2; a start from the guide only on low notes or from a
  smoothed latent; the hints as the start (one take settles it).

## Reframed (Kirill, 2026-12-21)

"Then the whole noncommercial tag is irrelevant. The spike was about its usage. Can we spike any other way
reliably?" The intent was to try a ready-made melody-conditioned model before training our own adapter; JASCO cannot
sing lyrics, so that shortcut does not exist. The reliable stand-in for the adapter is A1/A2: they give ACE what an
f0/timing adapter would (pitch and timing, no singer's timbre) through inputs ACE already has — codes for pitch and
words, a voiceless noised start for register. If A1/A2 sound less synthetic and keep the melody, the adapter's
outcome is shown and training it is justified (it removes the crutches: octave aliasing in the codes and the
voiceless carrier). Proxy limits: a voiceless carrier can leak its own timbre (answer 4), which an adapter would
not; so a loss on A1/A2 from timbre leak does not falsify the adapter, while a loss from melody/words does weaken it.
A sharper, still training-free proxy is pitch-limited LM codes (route 2, about a day). A3/A4 test other directions
(conversion, a natural singer), not the adapter.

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

- **A4, natural-sounding non-commercial singer:** the guide vocal sung from the score by a non-commercial singing
  synthesis model with a natural voice (YingMusic-Singer or Vevo1.5's melody-controlled mode, both rejected earlier
  only for their non-commercial weights), same notes and timing, then a normal K=2 cover. Answers whether a voice that
  does not sound synthetic is enough, without removing the voice. JASCO (the non-commercial model named in
  `2026-12-21-ace-direct-conditioning.md`) is not an arm: it is chord/melody-conditioned text-to-music and does not sing
  lyrics, so it cannot carry our words; noted here so it is not re-proposed.

## Control and its arrangement

Revised after a second reader (2026-12-21) found the first arrangement could mislead.

- **Accompaniment held equal:** every guide (A0–A3) carries the same accompaniment stem, mixed the same way; only the
  vocal part differs. Otherwise A1/A2 against A0 confounds voice with accompaniment.
- **Fixed seeds, no picking:** every arm runs seeds 1–4; the listener hears seeds 2 and 4 of every arm (same seeds for
  all arms), never a gate-picked best take, which would bias against A0.
- **Blind, shuffled, loudness-matched, same 40 s excerpt** (first verse + chorus).
- **Known-different anchor:** the old flat Awata guide's take (the listener called it "very synthetic") against A0
  ("decent"), same seed. This is a contrast the listener has actually made. (Plain ACE is not an anchor: it sings a
  different tune, and "less synthetic" was never said of it.) If this pair is not called, the session cannot separate
  arms.
- **Duplicate check:** A0 seed 2 against A0 seed 4, and one arm pair repeated later in a second blind session. A clear
  preference on the duplicate, or a reversal on the repeat, means the listening cannot separate arms.
- **Melody gate on any win:** an arm's "less synthetic" counts only if, seed by seed against A0, its note hits and
  kappa stay within A0's own seed range (A0 note hits run 0.883–0.980 across seeds) and recall is not lower. A win
  that drifts toward ACE's own tune is not a win.
- **Measured alongside, not instead:** note hits (score-note medians within 50 c), kappa, GigaAM recall, skipped
  lines, ringing, in-note motion and vibrato, accompaniment similarity, distance to the Awata voice. A falling
  Awata distance alone means nothing: it falls trivially when Awata is removed.

## Answers, enumerated (before the run)

1. **A1 or A2 less synthetic and passes the melody gate.** Commit to the no-voice route: non-commercial pipeline
   next, then the commercial rebuild of the code path (pitch-limited codes, then the score-to-code mapper). Awata
   stays only as a performance model.
2. **A1 or A2 less synthetic but fails the melody gate** (octave slips, drift to ACE's tune, recall drop). Direction
   holds; training goes to pitch pinning first (pitch-limited codes, f0 adapter).
3. **Only A3 or A4 less synthetic** (and passes the gate). Timbre is the problem but codes from a voice are needed: next is
   for A3 a commercial SVC (SoulX-Singer-SVC, Apache-2.0); for A4 a commercial-clear natural singer (our own trained
   voicebank or SoulX-Singer score mode); no mapper/adapter training yet.
4. **A different artefact, not natural:** A1/A2 lose the Awata sound but ACE sings with the sine/flute or a hum
   timbre (seen before: sine at K=0 gave recall 0.00 and was copied "as an instrument line"), or A3 adds its own
   conversion artefacts. The voiceless start needs a voice-like but non-synthetic carrier; next spike on that carrier.
5. **No arm differs from A0** (anchors pass). The synthetic sound does not come from the guide voice. Next suspects,
   from the tree: the accompaniment in the noised start (accompaniment similarity rose 0.80 → 0.86 at K=2) and the
   codes' texture digits. "Remove the middle man" and P3 are falsified for this purpose.
6. **An arm is more synthetic than A0.** That arm's route is dropped; the others still answer.
7. **Could not tell:** an anchor or the duplicate check fails, or results split by seed with no majority. No training
   commitment; redo with longer excerpts, more listeners, or more seeds.
8. **Could not find out:** an arm cannot be built (codes from one audio and noised start from another not supported
   without more than a throwaway node change; no SVC runs here; GPU not available inside the time-box). Record which
   arm and why; the others still answer.

## What the spike ships

Nothing. Any node change or script is throwaway, archived in `exp_output/spike_no_voice/`.
