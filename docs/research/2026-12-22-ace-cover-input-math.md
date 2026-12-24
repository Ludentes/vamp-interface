---
status: live
topic: music-generation
---

# ACE cover mode as math: how each input enters, which ones fight, where the words go, and which curves we can apply

Kirill, 2026-12-22: "Review the math of the whole process. I mean on the architecture level how does ACE accept each
input we give it. Which cancel each other. Where inside the layers is text lost probably. Can we just
multiply/divide/add a curve to our inputs given the math." Also: "If architecture give any other ideas or revelations
relevant to wider tasks let's not miss them."

Architecture facts and citations come from `2026-12-21-ace-direct-conditioning.md`, *How ACE-Step 1.5 is conditioned*.
Our settings come from `docs/guides/ace-cover-production-recipe.md`. New measurements in this doc are marked
**measured** and come from `exp_output/fundamentals_acceptance/diagnosis_recall/`. The probes themselves are described
in `docs/guides/ace-diagnostic-techniques.md`.

## The process as equations

Our inputs: the guide audio g, the lyrics L, the caption C (with bpm, key and time signature), cover strength s = 1.0,
noised start K, N = 8 Euler steps, shift 3, cfg 1.0, timbre reference silence, LM off.

1. **Guide mix:** g = n(n(v) + 0.5·n(p) + d), where n is peak normalisation, v the dry Awata vocal, p the piano/band stem
   and d the kit (RMS-matched 6 dB under v). The band level is set by peaks, not loudness, so it is not controlled
   across styles.
2. **Latent:** z = E(g) ∈ R^{T×64} at 25 Hz. E is a nonlinear conv encoder, so E(v + band) ≠ E(v) + E(band).
3. **Codes:** c_j = FSQ(Pool_j(W·z[5j..5j+4])), one of 64,000 values per 200 ms (16 bits). Each window is pooled
   on its own. Digits 0 and 2 carry pitch class, aliasing at 6 and 12 semitones; digits 1, 3, 4 and 5 carry mix
   texture (voice, words, band, onsets).
4. **Hints:** h = Detok(c) ∈ R^{T×64}. The DiT's source channel is h on steps k < int(N·s); after that it is silence.
5. **Text memory:** M = pack[TextEnc(C), LyricEnc(Emb₀(L)), τ_silence]. There are no phonemes, durations or timing:
   the lyric tokens are just a sequence. Every DiT layer cross-attends to M through one softmax.
6. **Start:** x_K = σ_K·ε + (1−σ_K)·z, with σ = 3t / (1 + 2t) and t = 1 − k/8. K=2 gives σ 0.90 (10 % guide
   latent); K=3 gives σ 0.83 (17 %).
7. **Steps k = K..7:** x ← x + (σ_{k+1} − σ_k)·v_θ(x, σ_k; [h | mask], M). These are the DiT's 24 layers. The
   lyric-to-time alignment shows up in cross-attention heads of layers 2–6 (the heads ACE's own lyric score reads).
8. **Output:** audio = D(x₀).

## Which inputs cancel or fight each other

- **The noised start removes the steps where the codes matter most.** Hints act on steps 0..sN−1, and the noised start
  skips steps 0..K−1. At high noise the DiT lays out the song: where the voice is, and where each line goes. At K=3
  that layout is not done by the codes any more. It is inherited from the 17 % guide latent in x_K, and the codes only
  refine it on the remaining 5 low-noise steps. So for word placement, z (the full mix) matters more than we assumed,
  and the codes less. A corollary: with K=3, any s < 0.5 means the hints are never used at all.
- **One mix, two channels.** z and c both come from g, so a band in g reaches the DiT twice. It is 17 % of the
  starting picture, and it also takes up code capacity. Today we cannot change one without the other.
- **The band overwrites the codes' melody digits (measured).** In the jazz guide's sung windows, band vs voice alone:
  the pitch digits agree only 27 % of the time (timing-destroyed baseline 6 %), the texture digits 62 %, exact codes
  7 %. Hint cosine is 0.94 and latent cosine 0.71. In a 200 ms window the attention pool hears the walking bass and
  the comping chord, so the "pitch here" digits often name the band's notes, not the sung one. Comparison across songs:
  *Results across songs* below.
- **Caption and lyrics share one softmax.** In every cross-attention, the caption tokens and the lyric tokens are keys
  in the same softmax, so attention mass spent on "walking bass, brushes, jazz piano" is taken from the lyric tokens.
  This fits the neutral-caption arm (+0.2 recall, `spike_jazz_words`). It is a real but small effect.
  **Checked 2026-12-24:** caption tokens get only 1-2 % of the attention in the layers that read the words, so this is a weak explanation of the gain (`docs/number-guide/findings.md`).
- **Caption vs guide.** A caption that names a band, over a vocal-only guide, makes ACE invent the band, but not the
  swing (plain ACE does not swing from the caption, 0.98–1.07). The swing came from the band in the guide (cover swing
  1.45 with the band, about 1.08 voice-only). So the band carries the groove and also costs the words. That is the
  trade-off.
- **Overall level is not the cause; the kit's level in the consonant band is (measured; corrected).** Voice minus
  band per sung window, whole spectrum: jazz +5.5 dB, blues +15.2, modal +7.6, electro +4.5 (300–3400 Hz: +11.1, +23.7,
  +14.1, +15.5). This first reading made "level" look irrelevant, and the first version of this doc said so. That was
  wrong. In the **3–8 kHz consonant band** the jazz guide's kit (brushes, ride) is **16.4 dB louder than the voice, in
  100 % of sung windows**. In blues, modal and electro the voice is 13.5–21.5 dB above everything there. The kit is
  RMS-matched 6 dB under the voice overall, but brush and ride noise puts almost all its energy where the fricatives and
  stops are. The thin-band spike (`exp_output/fundamentals_acceptance/spike_thin_band/report.md`, K=3, 8 seeds)
  agrees:
  - kit only: recall 0.31;
  - bass plus kit: 0.19;
  - full band 12 dB down: 0.64. That moves the consonant band from −16 to about −4 dB, still under the kit.
  - vocal only: 0.82.

  Prediction: the jazz guide keeps its words once the kit is under the voice in 3–8 kHz, whether by a high-shelf cut
  on the kit, a lower kit level (−18 dB or more), or a kit without noise cymbals. That is a frequency curve on one
  stem.
- **Blues is a different cause.** Its band is quiet in every band, yet the vocal-only blues still reaches only 0.49
  (merged-line rescore 0.60), and its guide reads 0.50–0.55. The blues guide itself is hard to hear: 60 bpm, long held
  syllables at 0.72 notes/s, repeated lines. Its melody also fails without the band (kappa 0.48). The blues needs a
  guide-performance fix, not a mix fix.
- **No guidance term.** cfg is 1.0 (turbo distilled), so nothing amplifies the lyric condition against the rest.

## Where the words are probably lost

In order along the path:

1. **Guide:** partly. The ASR reads the jazz guide at 0.68 and the blues guide at 0.50, but every jazz spike guide
   read 0.68–0.82 whatever its covers did. Not the main loss.
2. **VAE:** unlikely. The latent is near-lossless for the mix (posterior std 0.0003; decoded latents are listenable).
3. **Codes:** a loss of information about the voice. With a band, each 200 ms code spends its 16 bits on the mix, and
   the voice's pitch digits are overwritten (73 % of jazz sung windows). The codes then no longer say "a voice is
   singing this note here".
4. **Start latent:** a loss of layout. At K=3 the DiT starts from a picture that is 17 % band-heavy mix. Where the band
   dominates the voice's pitch content, the starting layout reads as instrumental.
5. **DiT cross-attention, layers 2–6 (where it shows):** lyric tokens must be placed on frames that look like singing.
   When the codes and the start latent describe band frames, alignment fails and whole lines are skipped. ACE's own
   lyric-alignment score agrees: K=3 jazz coverage 0.59 with the band, 0.89 voice-only.

Which of 3 and 4 dominates is not known. The channel-split arm below decides it.

## Curves we can apply (multiply, divide, add)

These are ordered by cost and by how well each fits the math. "In-distribution" means each frame the DiT sees still
looks like something it was trained on.

1. **Route different audio to the two channels.** Codes come from the voice alone (or voice plus kit); the start
   latent comes from the band mix, or the other way round. This is pure routing: `KSamplerAdvanced` takes any latent,
   and the cover node takes the codes' audio. The 2×2 also answers *where*: whichever channel's band version kills the
   words is the one. Best first test. Cost: driver change and about 30 min of GPU time.
2a. **A frequency curve on the kit (first, given the 3–8 kHz result).** High-shelf the kit stem (or swap its brushes and
   ride for less noisy hits) until the voice leads in 3–8 kHz on every sung window. The rule to check with
   `band_vs_voice.py`: voice ≥ +6 dB over the band at 3–8 kHz in at least 90 % of sung windows. This is a linear filter
   on one stem before the encoder, so it is in-distribution.
2. **A time-varying gain on the band before encoding (a sidechain duck).** g = n(n(v) + a(t)·band), with a(t) low on
   sung 200 ms windows and 1 in the gaps. Codes are local per window, so a curve at 200 ms resolution maps one-to-one
   onto codes. The voice's windows get clean pitch digits; the gaps keep the groove. A multiply before the nonlinear
   encoder, so it is always in-distribution (it is just a mix).
3. **Hint interpolation per frame.** h(t) = α(t)·h_voice + (1−α(t))·h_band, with α near 1 on sung frames. Hints are
   continuous, and voice and band hints already have cosine 0.94, so the mix stays near the manifold. It changes only
   the codes channel. The node needs a second guide input.
4. **Latent arithmetic in the start.** x_K = σε + (1−σ)·[z_v + β(t)·(z_mix − z_v)]: the band's share of the starting
   picture becomes a curve over time. E is nonlinear, so check first, on the CPU, how far z(mix) − z(v) behaves as "the
   band". The per-frame σ itself must not become a curve: the DiT takes one scalar time, so that would be off
   distribution.
5. **Lyric attention gain.** Add log β to the attention logits of lyric keys (in layers 2–6, or in all layers). That
   shifts the shared softmax from caption to lyrics. It is the cross-attention version of prompt weighting. Cheap,
   single pass; the lyric-coverage node already hooks these layers. Off distribution for large β, so try β 1.2–2.
6. **Lyric-only guidance.** v = v(M) + w·(v(M) − v(M without lyrics)), with w 1.5–3. That is classifier-free guidance
   on the lyric condition alone; ACE 1.0 shipped a separate lyric guidance scale. It costs two passes, and the turbo
   model is distilled for cfg 1, so artefacts are possible.
7. **Caption without instrument words when the guide carries the band.** Already measured: +0.2.

Not recommended: a per-frame noise level; scaling the latent z as a whole (the VAE latent has a fixed scale the DiT was
trained on); multiplying the hints by a gain (the hints are not a loudness).

## Revelations for the wider work

- **Guide design should be two stems, not one mix.** The codes and the start latent are separate inputs we can feed
  differently. The guide builder should emit the voice and the band separately, and the cover node should take both.
  That changes songfirst Phase B (the guide and cover port) and the electro-swing rebuild.
- **The same split answers the synthetic-voice problem.** The Awata timbre rides on the start latent, and the melody
  digits ride on the codes (`2026-12-21-ace-direct-conditioning.md`). One channel can carry Awata for pitch and timing
  while the other carries something less synthetic. This is the same experiment family as *Route 1 / split the guide*.
- **A band in the codes also corrupts the melody digits, not only the words.** This may be part of why low notes need
  the noised start: any accompaniment in the guide's register competes for the pitch digits. Guides should keep
  accompaniment out of the vocal's octave (bass below, comping above or absent) even where the words survive.
- **The singing keeps its swing without the band (measured, thin-band spike).** On the separated vocal (score-guided
  measure, control passed: swung guide 1.43, straight guide 0.93), the vocal-only jazz covers read 1.17, the band covers
  1.16 and the straight covers 0.85. So a vocal-only guide passes the vocal's swing; the mix-level drop (1.45 to 1.08)
  is ACE's own straight band. Then a band that swings is a separate problem from the words.
- **Swing has to come from somewhere other than the band in the codes.** Candidates: a kit-only start latent (the kit
  has no pitch to overwrite pitch digits), a ducked band, or the vocal's own swung timing if ACE keeps it. The
  thin-band spike measures the kit-only and vocal-only cases.
- **Repeated lines (blues AAB).** M has no timing and no positions beyond token order. Two identical lines are two
  identical token runs, and the monotonic alignment can merge or skip one of them. This could be an ACE-side loss on
  top of the ASR confusion, so blues needs per-line lyric coverage, not only the merged-line re-score.
- **A CPU preflight gate is possible.** If code disturbance on sung windows predicts cover recall across songs, a guide
  can be rejected before any GPU run. *Results across songs* tests this on four songs.
- **K is a layout dial, not only a melody dial.** Higher K hands more of the song's layout to the guide latent. With a
  clean guide that helps the words (K=3 beat K=2 everywhere); with a busy guide it hands over the band's layout too.

## Preventing overlaps in future guides (Kirill, 2026-12-22: "Should we do it smarter? Can we somehow prevent such overlaps for future guides?")

The guide is a control signal, not a final mix: ACE redraws the band anyway. So the guide's band only has to carry
the groove and the harmony, and it may only use the time and frequency space the voice is not using. Today we have
half of that rule:
- the accompaniment's notes already avoid the melody's pitch classes and clashing intervals (`accomp._place`,
  `clashes`);
- the drums have no rule. They are synthetic noise (`drums.py`: clap, snare, hat and ride are all noise bursts), mixed
  by whole-song RMS. That is how the jazz kit ended up 16 dB over the voice at 3–8 kHz.

Proposed design, all in `scripts/music_symbolic/guide.py`, applied to every `--acc` kind:
1. **Carve by construction (a time-frequency curve).** STFT the voice and the band stem (about 20 ms frames). In each
   time-frequency cell where the voice has energy, scale the band down so it sits at least a margin m (say 10 dB) under
   the voice: g(t, f) = min(1, |V(t, f)| / |B(t, f)| · 10^(−m/20)). Where the voice is silent or has no energy at that
   frequency, g = 1, so the groove stays in the gaps and in the lanes the voice does not use. This is the guide version
   of a sidechain dynamic EQ, and it is linear, so it stays in-distribution. Smooth g over time and frequency to avoid
   musical-noise artefacts.
2. **Gate.** After mixing, measure voice minus band on sung 200 ms windows at 300–3400 Hz and 3–8 kHz (the
   `band_vs_voice.py` logic, moved into `guide.py`). Write the numbers to the guide JSON. Refuse the guide if the voice
   is under +6 dB in more than 10 % of sung windows in either band. With carving on, the gate should never trip; it
   catches a regression or a new texture.
3. **Pitch lane (later, if the code-disturbance table supports it).** Keep the bass and comping out of the vocal's
   octave in sung windows, so the codes' pitch digits name the sung note.
4. **Tests:** synthetic stems (a noise kit over a vowel) must trip the gate uncarved and pass carved; the carving must
   leave the band untouched where the voice is silent.

Check after building: re-make the jazz guide carved, confirm with the probe, then one GPU arm (K=3, 8 seeds) against
the voice-only 0.82 and the band 0.09. Also measure whether the carved band still carries the cover's swing.

## Carved guide on jazz (GPU, 2026-12-22, `exp_output/fundamentals_acceptance/spike_carve/report.md`)

The carved band guide (gate passed: +20.1 dB at 300-3400 Hz, +14.7 dB at 3-8 kHz; the guide itself reads recall 0.82
and swing 1.39) gave K=3, 8 seeds:

| Arm | Recall | Lines skipped | ACE lyric coverage | Mix swing | Vocal swing |
|---|---|---|---|---|---|
| Full band | 0.09 | 6 | 0.59 | 1.45 | 1.16 |
| Band −12 dB | 0.64 | 1 | 0.84 | 1.26 | 1.08 |
| **Carved band** | **0.65** | **0** | **0.90** | 1.15 | 1.05 |
| Voice only | 0.82 | 0 | 0.89 | 1.08 | 1.17 |

Answer (c): better than turning the band down, but under the 0.70 bar; swing not kept.

The new fact is that ACE's own lyric coverage is now as high as voice-only (0.90 vs 0.89), with no line skipped. So
in the carved covers ACE places every line, and the alignment layers are no longer where words go missing. The
remaining gap, 0.65 vs 0.82, is not ACE's band masking the voice in the output mix: the harness already transcribes
the separated vocal (`scripts/music_eval/audio.py`, Kim mel-band roformer, before ASR), so cover recall is a
separated-vocal measure. Re-scoring the separations made for the swing measure confirmed it: identical medians, C1
0.647, A1 0.818, B3 0.637 (`exp_output/fundamentals_acceptance/diagnosis_recall/sep_vocal_recall/`). So ACE places every
line but sings the words less clearly when the guide carries a band. Candidates, in the order the data suggests: the
bass (bass plus kit 0.19 vs kit only 0.31 in the thin-band spike; the bass's notes compete for the codes' pitch digits);
band energy outside the carved lanes (below 250 Hz, above 8 kHz); the 10 dB margin. The code-disturbance table below,
and a carved arm with the bass also kept out of the sung codes, decide between them.

Confound: C1 used the stress-fixed lyric file (`Пропа́ла`); the earlier arms used the scratch copy (`Пропала́`).

## Bass out from under the singing (GPU, 2026-12-22, `exp_output/fundamentals_acceptance/spike_carve_bass/report.md`)

| Arm (jazz, K=3, 8 seeds) | Recall | Skipped | ACE lyric coverage | Mix swing | Vocal swing |
|---|---|---|---|---|---|
| C1 carved band | 0.647 | 0 | 0.896 | 1.15 | 1.05 |
| D1 carved, bass ducked too (0–8 kHz) | 0.694 | 0 | 0.890 | 1.15 | 1.05 |
| D2 carved, no bass at all | 0.705 | 0 | 0.895 | 1.36 | 1.10 |
| Voice only | 0.818 | 0 | 0.888 | 1.08 | 1.17 |

Answer (b), but only marginally: D2 clears the 0.70 bar by 0.005, and D1 and D2 cannot be told apart at 8 seeds. The
bass costs about 0.05, inside the seed spread. Every band guide tried so far plateaus at 0.64–0.70 against 0.82
voice-only, while ACE places every line. D2 is the first band arm with the cover's mix swing near the bar (1.36), and
the probe may be reading ACE's own bass there. Next: the channel split, to see whether the remaining band cost comes
through the codes or through the start latent.

## Channel split and seed-paired analysis (2026-12-22)

Channel split (`exp_output/fundamentals_acceptance/spike_channel_split/report.md`, K=3, 8 seeds): S1, with codes from
the voice-only guide and the start latent from D2, reached 0.716. S2, with codes from D2 and the start latent from the
voice-only guide, reached 0.694. By medians the test answers (d), since the seed range is about 0.3.

Comparing seeds pairs them up (`exp_output/fundamentals_acceptance/diagnosis_recall/paired/`; every arm uses the same
8 seeds, and seeds 1, 2 and 8 are weak in all of them). Exact sign-flip test, n = 8, so the smallest possible p is
0.008:
- Voice-only (A1) beats every band arm on 7–8 seeds out of 8. Against D2 the gain is +0.07 median and +0.09 mean,
  p 0.016.
- S1 and S2 match D2 seed for seed (p 0.69 and 0.89), and both lose to voice-only (p 0.047 and 0.016). Clearing the band
  out of either route alone does not recover the words.
- Among the band arms, C1 and B3 trail D2 on 5 seeds (p 0.062), while D1 ties D2.

Lyric confound ruled out (`spike_voice_newlyrics`, 698d8c0d): voice-only re-made with the stress-fixed lyrics (V1)
scores 0.806 (A1 0.818; paired p 0.69). Against V1, every band arm loses on 6–8 of 8 seeds: D2 by −0.07 median
(p 0.031), S1 by −0.07 (p 0.016), S2 by −0.08 (p 0.008).

Reading: the band's remaining cost (about 0.07–0.10 of recall) is real, and it comes through both routes. Clearing
either the codes or the start latent alone does not recover it. A carved band guide is therefore not word-equivalent to
voice-only, and the recipe stays voice-only for band styles. What the band buys is cover swing (D2 1.36 against 1.08
voice-only), so the remaining trade is words against groove. Ways to get groove without the band in the guide: a
caption, a swung vocal performance (vocal swing survives voice-only), or a band added after ACE.

Method note for all future arms: compare seed-paired, not by medians. Medians at 8 seeds cannot resolve gaps under
about 0.15; paired differences resolve about 0.07.

## Combining a voice-guided and a band-guided pass (idea, Kirill, 2026-12-22)

Kirill's question: take part of the result from the voice guide and part from the band guide, then combine. There are
three places to combine, in order of cost:
- **After ACE: stems.** Separate the vocal from a voice-guided take and the instrumental from a band-guided take of
  the same score, and mix them. This is CPU only and the existing V1 and D2 takes can be reused. Both follow the same
  guide grid, but each take places its own micro-timing and chord voicing, so the risk is drift or clashes between the
  two. Check: onset alignment per phrase, and a listen.
- **Inside the sampler: by step.** Two cover nodes, one per guide, and two chained `KSamplerAdvanced`: the first steps
  with the voice guide, the last steps with the band guide (leftover noise handed over). Stock nodes only. The maths
  predicts that the words are placed in the early steps (the lyric alignment and layout steps) and texture comes late.
  But swing is note timing, which is also decided early, so the late band steps may add timbre and not groove.
- **Inside the sampler: by blend curve.** At each step, take a weighted sum of the two velocity predictions,
  v = v_voice + w(t)·(v_band − v_voice), with w low early and high late. This needs a small custom node (cheap).
  The step split is the special case where w jumps from 0 to 1.

Pre-registered: the step split keeps voice-only recall (≥0.78 paired against V1) if the words are decided in the
voice steps. Swing above 1.25 would show the band steps still move timing.

## Combining the passes: result (GPU + CPU, 2026-12-22, `exp_output/fundamentals_acceptance/spike_combine/report.md`)

| Arm (jazz, K=3, 8 seeds) | Recall | Paired vs V1 (p) | Mix swing | Vocal swing | Answer |
|---|---|---|---|---|---|
| V1 voice-only | 0.806 | — | 1.095 | 1.16 | ref |
| D2 carved band, no bass | 0.705 | −0.07 (0.031) | 1.361 | 1.10 | ref |
| M: V1 vocal over D2 band (stems) | 0.738 | −0.046 (0.047) | 1.375 | 1.16 | (c) |
| E1: voice guide steps 3–4, band steps 5–7 | 0.784 | −0.022 (0.375) | 1.048 | 1.28 | (b) |
| E2: voice steps 3–5, band steps 6–7 | 0.773 | −0.045 (0.031) | 1.061 | 1.24 | (d) |

- **The guide switch confirms the maths' timing prediction.** Groove is decided in the same early steps as the words,
  so late band steps add nothing to the mix swing. They did raise the vocal's own swing (1.16 → 1.28), which was not
  tested for.
- **M exposes a measurement fact.** Its vocal is exactly V1's, yet recall drops 0.046 once the swung band sits under it
  in the final mix (separation and masking). So about half of the band arms' "word cost" (0.07–0.10) may come from the
  final mix, not from ACE singing less clearly. The test: separate a D2 cover, raise its vocal, and remix
  (`spike_remix`).
- M also drifts: 17 of 88 phrases are more than 40 ms off from the D2 vocal, clustered at 34–44 s.

## Vocal-forward remix (CPU, 2026-12-22, `exp_output/fundamentals_acceptance/spike_remix/report.md`)

D2 covers were separated and remixed. Answer (b), weak:
- R0, the round trip at 0 dB, costs nothing (paired diff 0.000 against D2). This is the control.
- With the vocal +4 dB, recall is 0.784 (−0.034 against V1, p 0.031) and the swing is kept at 1.35.
- +8 dB is no better than +4 dB.
- The skipped lines of seeds 2, 6 and 8 survive every remix, so they come from ACE's singing, not from the mix.

The earlier "half the cost is the mix" guess is mostly wrong. The band guide does make ACE sing some lines less
clearly, and that cost shows mainly on weak seeds.

What this means for production: the pipeline makes 8 seeds and keeps the best, so medians understate the finals. The
best band-guide takes (D2/R4 seeds 1, 3 and 7: recall 0.80, 0 skipped, mix swing 1.3–1.6) sit near the best
voice-only take (0.84). Whether the groove is worth that is a listening call: `exp_output/fundamentals_acceptance/listen_jazz_groove/`.

## Blues words: the line is too slow for ACE (2026-12-22, `exp_output/fundamentals_acceptance/spike_blues_words/report.md`)

Answer (b), with (a) as a smaller part: the words are lost inside ACE.
- **Where:** lines 1–2 ("пять пультов на столе а толку нет") keep 0.09 of their words in the covers. Whisper reads
  them perfectly in the guide. These lines carry 47 % of the loss, and lines 4–6 another 43 %.
- **Why:** a blues line is 4 bars at 60 bpm, 16 s for about 11 syllables (0.72 notes/s). ACE's lyric alignment gives
  line 1 only 2 path frames, against 53–100 for a jazz line. Across 72 line-takes, path frames correlate 0.79 with ASR
  coverage.
- **Ruled out:**
  - measurement: AAB alignment costs at most 0.05;
  - lyric/melody fit: all 37 stresses are on beats;
  - holds and consonant level: no correlation;
  - the caption: a neutral caption gave 0.50 against 0.51.
- **The guide is part of it:** GigaAM misreads 15 of 54 guide words.
- **One-factor arm on the shard:** the same guide time-stretched to 90 bpm (FAST) raised recall from 0.509 to 0.741.
  It was better on all 8 seeds (p 0.008), with 0 skipped lines, and lines 1–2 went from 0.14 to 0.64–0.71.

General lesson: ACE places a lyric line only if the line is sung densely enough. A line that is long in seconds and
sparse in syllables loses its words. A composer-side gate is wanted: a maximum line duration, or a minimum syllable
rate. FAST is a diagnosis arm only; the real fix is a faster or denser blues score, which is being tested as
`spike_blues_tempo`.

## Blues re-drafted faster (shard, 2026-12-22, `exp_output/fundamentals_acceptance/spike_blues_tempo/report.md`)

| Arm (K=3, 8 seeds) | s / line | notes/s | Recall | Skipped | Paired vs B0 (p) | Mix swing |
|---|---|---|---|---|---|---|
| B0, 60 bpm | 16.0 | 0.72 | 0.509 | 2 | — | — |
| T76, re-drafted | 12.6 | 0.91 | 0.589 | 2 | +0.10 (0.016) | 1.10 |
| T90, re-drafted | 10.7 | 1.08 | 0.688 | 1 | +0.20 (0.008) | 1.16 |
| FAST, 60 bpm guide stretched ×1.5 | 10.7 | 1.08 | 0.741 | 0 | +0.22 (0.008) | — |

Answer (b), borderline: tempo is the lever (T90 equals FAST, p 0.70), but 90 bpm alone does not reach the bar. Line 1
locks once a line is at most about 11 s and about 1 note/s. Line 2 still drops in 4 of 8 seeds at 90 bpm. The covers
flatten the shuffle (1.1–1.2 against 1.7 in the guide). First calibration for a composer gate: warn above 11 s per sung
line or below 1.0 notes/s. Next levers: more syllables per line (denser rhythm, which is the composer's job), or a
2-bar vocal phrase with a 2-bar fill.

## Results across songs

`diagnosis_recall/code_disturbance.py` compares each guide with its band and the same guide with the voice alone, on
sung windows. Blues is measured on its first 80 s. Cover recall is the K=3 median from the acceptance runs; electro is
the electro-swing acceptance RU cover.

| Song | Latent cos | Hint cos | Pitch digits same | Texture digits same | Exact code | Cover recall | 3–8 kHz voice − band |
|---|---|---|---|---|---|---|---|
| Jazz | 0.71 | 0.94 | 0.27 | 0.62 | 0.07 | 0.09 | −16.4 dB |
| Blues | 0.95 | 1.00 | 0.72 | 0.80 | 0.35 | 0.30 | +21.5 dB |
| Modal | 0.88 | 0.98 | 0.56 | 0.66 | 0.20 | 0.95 | +13.5 dB |
| Electro | 0.90 | 0.99 | 0.58 | 0.69 | 0.20 | 0.87 | +19.1 dB |

What this shows:
- **Jazz is the outlier on every stage:** the lowest latent cosine, and pitch digits kept in only 27 % of sung windows,
  against 56–72 % elsewhere. The jazz band disturbs what ACE receives far more than the other bands do, which fits the
  word loss.
- **Blues is the least disturbed song and still loses words.** That confirms its cause is the guide performance, not
  the band.
- **A preflight gate is possible but only weakly supported.** A rule such as "pitch digits kept in under 40 % of sung
  windows, or latent cosine under 0.8" flags jazz and none of the others. With one bad case in four that is a
  hypothesis, not a validated gate. It costs about 2 minutes of CPU per minute of song, against about 15 minutes of GPU
  per arm. The spectral clearance gate in `guide.py` already catches the jazz guide in seconds, so this one stays a
  diagnostic until more songs back it.

## Open

- Channel-split 2×2 on jazz (curve 1). It decides between the codes and the start latent as the place the words go.
- The duck curve (2) as the first production-shaped fix, if the 2×2 points at the codes.
- Linearity check of E for latent arithmetic (4), on the CPU.
- Lyric attention gain and lyric-only guidance (5, 6): a small node, after the routing tests.
