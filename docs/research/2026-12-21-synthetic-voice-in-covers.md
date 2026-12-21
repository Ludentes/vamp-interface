---
status: live
topic: music-generation
---

# Synthetic-sounding voice in noised-start covers: diagnosis, controls and ideas

Discussion record, 2026-12-21. Collects what we measured, what we know about ACE's controls, and every idea raised
for making noised-start covers sound human. Research is running in `docs/research/sources/2026-12-21-ace-lora/`
and `docs/research/sources/2026-12-21-guide-voice/`; the action list is in `docs/music-backlog.md`.

## The observation

A listener heard an uncanny quality in the English K=2 covers (`exp_output/ace_en_cover/`), worst in
`umka_v3b_en_cover_fix_3_e4piano_k2_s3` and still present, weaker, in `umka_v3b_en_cover_fix_1_e4_k2_s3`. Words tried
in turn: "reverb", "metallic", "robotic"; the listener settled on **synthetic**.

## What the measurements say

- **Not reverb.** Echo decay (gate 400 ms), median over takes: EN K=2 130 ms (late tail 165), EN K=0 176 (183), RU K=2
  168 (187). The noised start made EN slightly drier. `fix_3` is 85 ms. Decay varies with the seed (60-399 ms within
  one cell); `umka_v3_en_cover_fix_2_g4_k2_s2` sits at 399 ms.
- **Not the ringing metric.** `fix_3` rings 9.9 dB (gate 12). Narrow peaks in the alt-song takes sit at the same
  frequencies across seeds (about 2.2, 2.4, 2.6, 3.0 kHz; `exp_output/ace_en_cover/probes/ringing_peaks.py`,
  `results/ringing_peaks.txt`), a fixed resonance worth a notch later, but not what the listener means.
- **Closeness to the guide voice fits.** Vocal MFCC distance to the Awata guide vocal: `fix_3` 31.4 (the closest of
  all cells), K=0 baseline 37.5, other picks 40-50. The listener's ranking follows it.
- **Nothing measures it yet.** The harness checks note accuracy, so a take that copies the guide's flat pitch line
  scores better on melody. No vibrato, in-note pitch movement or guide-voice gate exists.

## Diagnosis

ACE has separate controls for melody, words and voice, and our cover node keeps them apart: the guide gives melody
codes, the timbre input is silence, and the caption sets the voice (stock ComfyUI feeds the guide to both, see
`ComfyUI/custom_nodes/ace_cover_control/__init__.py`). The noised start (K=2 of 8, about 10% of the guide signal
kept) bypasses that split: ACE starts from the guide itself, so it inherits the synthetic singer's timbre and its
flat, stepwise pitch line (no vibrato, instant transitions, no drift). Without it, ACE moved our low notes up.

**Principle:** the guide may pass ACE only what we control: notes, rhythm, word timing. Timbre, in-note pitch
movement, room and accompaniment sound must not survive.

## ACE controls we have

| Aspect | Control | Current use |
|---|---|---|
| Melody | FSQ melody codes from the guide; cover strength (steps steered); noised start K | codes, cs 1.0, K=2 |
| Words | lyrics, language tag, stress marks (RU) | plain (EN), acute (RU) |
| Voice | caption (text); timbre reference (separate audio input, `--timbre-ref`) | caption only, reference silent |
| Heavier | LoRA adapters | none |

The timbre reference was tried once (RU H3) at K=0 and scored on melody only; its effect on voice naturalness is
unmeasured.

## Earlier evidence on guide content

From the RU spike (`exp_output/ace_ru_cover/report.md`, K=0, excerpts):
- ACE takes its syllable plan from the guide. Word-free guides lost the words: sine 0.00 recall, "la" 0.44, flute
  0.37.
- An EN guide with RU lyrics worked, a little worse than the RU guide (kappa 0.36 vs 0.455, recall 0.41 vs 0.55). The
  guide's language need not match.

Both were before the noised start and on excerpts, which later proved unreliable screens; both need a retest at K=2
on full songs.

## Studio vocal chain, applied to the guide

Producers polish a voice that is already human; several steps push toward synthetic. For the guide:

| Step | For the guide |
|---|---|
| Pitch correction | reverse it: add scoops, overshoot, delayed vibrato, drift |
| Timing alignment | already exact; slight looseness risks the timing gate |
| Breath editing | add breaths before phrases |
| EQ | helps: tame the harsh resonances of synthetic voices |
| De-essing | mildly helpful |
| Compression | light only |
| Saturation / exciter | can mask vocoder buzz; too much is copied |
| Doubling, harmonies | hurts: blurs the melody codes |
| Reverb, delay | hurts: ACE copies the room |

The usual chain (EQ, de-ess, compression, a little reverb) belongs on the final ACE output. Processing cannot change
who is singing; voice conversion or a different singer can.

## Ideas, cheapest first

1. K=2 with a natural timbre reference: the separated vocal of an ACE plain take (ACE's own voice).
2. A voice description in the caption (natural, warm, breathy, gentle vibrato).
3. Humanise the guide: OpenUtau expression (vibrato, portamento, drift, breathiness) or f0 resynthesis; add breaths;
   EQ the synthetic resonances.
4. Convert the guide vocal into ACE's own voice with zero-shot singing voice conversion (no real person copied),
   if it keeps notes and timing exactly.
5. A more human guide singer from a better synthesis model, any language (DiffSinger voicebanks, Synthesizer V,
   recent zero-shot SVS).
6. Retest at K=2: EN guide with RU lyrics; scat whose syllables start where ours do, with varied consonants. Pure hums
   will not carry words.
7. Change what the noised start begins from: a smoothed guide latent; K=1-1.5.
8. A copy-check gate in picks (reject takes too close to the guide voice) and an in-note pitch-movement measure.
9. Heavier: a voice LoRA for ACE.
10. Held in reserve: a real singer's 30 s fragment, preferably used only to set the synthetic guide's expression
    (see the backlog's *Held in reserve*).

11. ACE as its own guide singer: self-cover passes (a K=2 take becomes the next guide), SVC into ACE's plain voice,
    or a score-to-melody-codes model. The first guide still needs a score renderer: ACE takes no note-level score.

Every cover experiment from now on reports guide-voice closeness and in-note pitch movement next to kappa.
