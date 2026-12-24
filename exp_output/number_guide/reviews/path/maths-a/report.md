# Maths against code: score, singer, mix, latent (reviewer maths-a, 2026-12-24)

Probes: `p1_onnx.py` (network sizes, random nodes), `p2_singer.py` (pitch line, vocoder), `p3_mix.py` and `p5_cut.py` (carving), `p4_vae.py` and
`p6_spec.py` (autoencoder); each has a `.out`. Paths without a folder: `guide.py` = `scripts/music_symbolic/guide.py`.
**wrong** = false, or not what the code does. **misleading** = the reader will conclude something the evidence does not carry. **minor** = small or wording.

Counts: 5 wrong, 13 misleading, 14 minor.

## Wrong

### W1. singer: the soft l was Awata's, not CHiAKi's
> "CHiAKi sang «флешки» with a soft l. We gave it the phonemes by hand, with a hard l. In the covers the start of the vowel (its second resonance) moved from 2392-2555 Hz to 1165-2313 Hz: ACE copied the new pronunciation."

- The numbers compare `old_*` (v5sq, v6d) with `new_*` (v6hd, v6hsq): `results/hard_l_v6h.txt`, `docs/research/2026-12-23-long-vowels-and-barks.md:178-181`. Those builds are the Awata guides; `v6hd` is the Awata arm
  in `docs/research/2026-12-23-chiaki-guide-retest.md` (*Setup*). CHiAKi's covers measured 1479-2258 Hz (`chiA`) and never had a soft-l version to compare with.
- It is three old takes against four new ones, two places each.
- **Replace:** "Our earlier singer, Awata, sang «флешки» with a soft l. We gave it the phonemes by hand, with a hard l. In the covers the start of the vowel (its second resonance) moved from 2392-2555 Hz (three takes) to 1165-2313 Hz (four takes): ACE followed the new pronunciation. CHiAKi gets the same hard l; its covers measure 1479-2258 Hz."

### W2. singer: `pexp` is not a 60 % share of the deviation
> "We let 60 % of the network's deviation through (setting `pexp`)."

- `expr` = 0.6 is an *input* of the pitch network. It blends two learned vectors in the condition, `expr * retake_true + (1 - expr) * retake_false` (`ds-deploy-toplevel.txt:234-245`; OpenUtau `DiffSingerPitch.cs:223-236`). The network then draws a new line.
  Nothing multiplies the deviation by 0.6. The authors: 100 % follows the singer's style, 0 % is close to the smoothed score (`ds-releases.txt:709`).
- **Replace:** "We ask the network for 60 % expressiveness (setting `pexp`). This is an input of the network, not a volume knob on its answer: 0 % keeps close to the written notes, 100 % sings fully in the singer's own style."
- The next sentence (89 % against 100 % within 15 cents) is right: `2026-12-21-guide-singers-ru.md:45`, one song.

### W3. mix: the gradient through the carve
> "For the carved band the push is multiplied by the gain. A cell with gain 0.0050 would hardly learn: it is nearly silent."

- True only if the gain is a constant. Here gain = 0.316 · voice / band, so in a cut cell the band's size cancels: output size = 0.316 · voice. A louder or quieter band changes nothing (gradient of its size is zero), and the push goes to the *voice*.
- Probe `p3`: band × 1.1 makes strongly cut cells 1.007 times louder; voice × 1.1 makes them 1.093 times louder.
- **Replace:** "In a cell that is not cut, the band gets the same push as the voice. In a cut cell the band's own loudness cancels out: gain · band = 0.316 · voice. So making the band louder there changes nothing, and the push goes to the voice instead."

### W4. mix: "21 % of the cells are cut" leaves out a step of the code
> "**During our word only 21 % of the cells are cut.** The rest of the band stays."

- `trace_mix.py` counts `min(1, target/band) < 1`. The code then widens each cut: `g = np.minimum(g, uniform_filter(g, size=(3, 3)))` (`guide.py`, `carve`). With that step 31-32 % of the cells are cut, 27 % by more than 1 dB (`p5.out`: 0.213 → 0.319; below −1 dB 0.203 → 0.268).
- The formula in the chapter leaves out the same step.
- **Replace:** "The code also softens the edges: a cell beside a cut cell is turned down a little too. **During our word about 32 % of the cells are turned down; 27 % of all cells by more than 1 dB.** The rest of the band stays." Fix the script too.

### W5. latent: the encoder jitter row
> "ComfyUI adds random changes to the network's inner numbers, so the same seed gave another take."

- No inner number is touched. The jitter is the random point from the cloud, added to the finished latent: `torch.randn_like(mean) * stdev + mean` (`comfy/ldm/audio/autoencoder.py:14`, `docs/number-guide/findings.md:11`). It is the same knob as the next row ("Middle or random point").
- It also contradicts two places in the chapter: "a random choice changes nothing" and "so it does not matter". It changed the finished latents (likeness 0.98-0.995) and word recall by a median of 0.007, at most 0.03 (`findings.md:14-17`).
- **Replace the two rows with one:** "Middle or random point (*encoder jitter*) | same guide, 8 seeds | ComfyUI takes a random point from the cloud, without a fixed seed. 99.5-100 % of the codes stay the same, but the same seed no longer gives exactly the same take: finished latents are 0.98-0.995 alike, word recall moves by about 0.01, at most 0.03. Now off."
- **And in *Middle and width*:** "So the cloud is practically a point: a random choice changes the latent by about 0.03 %."

## Misleading

### M1. singer: "So the singer matters"
> "So the singer matters, although nobody will hear it."

- The word gains are inside seed noise: "Word differences between the voices are within seed noise (sign-flip p .38 and .49)" (`chiaki-guide-retest.md`, *Results*); English plain p .13. Only the note starts are a clear loss (also in the guides: .83 against .91).
- **Replace:** "The word differences are within seed noise. The note starts are not: CHiAKi's looser starts are already in the guide (0.83 against 0.91) and show up in the covers."

### M2. singer: the softer CHiAKi
> "Softer CHiAKi (less tension) | same songs | metallic buzz 7.1 → 6.3 dB"

- `chiB` has tension −20 **and** breathiness +25 (`chiaki-guide-retest.md`, *Setup*). The measure is "high-band harmonics to noise", so extra breath alone would lower it. The pair 7.1 → 6.3 is the Russian jazz only (English 7.1 → 5.6, blues 7.7 → 6.5).
- **Replace:** "Softer CHiAKi (tension −20 and breathiness +25 together) | Russian jazz | harmonics over noise in the high band 7.1 → 6.3 dB"

### M3. singer: how the pitch and tension networks learned
> "**lengths, pitch, tension:** the difference from the recorded singer"

- Only the lengths have a plain error. Pitch and tension/breath are flow networks like the acoustic one: they start from noise, take 10 and 40 steps (`prefs.json:42-43`), and learn with the flow loss (`ds-cfg-variance.txt:123`; both ONNX files contain `RandomNormalLike` and a `Loop`, `p1.out`).
- So the scoop is one random draw as well. The chapter gives the reader the idea that only the mel is random.
- **Replace:** "**lengths:** the difference from the recorded singer; **pitch, tension, breath:** the same flow loss as ACE's generator, on curves instead of sound. So the pitch line, too, is a random draw."

### M4. singer: when a second render differs
> "The noise is new each time." / "The same score rendered again gives a slightly different guide"

- OpenUtau stores every phrase and returns the stored sound when nothing changed (`DiffSingerRenderer.cs:124-137`, tensor cache on in `prefs.json:43`). The same project file rendered again on this computer gives the *same* guide. New noise comes after a cleared store, on another computer, after any edit of the phrase, or when the pitch is drawn again (its result is not stored: `DiffSingerPitch.cs`, `pitchModel.Run`). Our build does draw it again.
- The table changes only the acoustic network's noise; pitch and tension were held fixed (`trace_singer.py`, `run`). A full rebuild differs more.
- **Replace:** "*In practice:* save the guide's audio. OpenUtau returns a stored phrase if nothing changed. But build the song again from the score, clear the store, or change computers, and every flow network draws new noise."
- Same point for *What we could improve*, "Fix the noise": random nodes sit in the pitch, tension, acoustic **and** vocoder files (`p1.out`), so it is a change in the model files or the runtime's seed, not only in OpenUtau's own code.

### M5. score: "ACE copies it from the guide"
> "The rhythm of the score is the strongest musical knob we have. ACE copies it from the guide and does not take it from the caption."

- No test ranks the knobs. And the copy is not reliable: the mix chapter shows a guide at 1.39 giving covers at 1.08 (voice alone), 1.15 (carved), 1.26 (band 12 dB down), and blues covers "flatten the shuffle (1.1-1.2 against 1.7 in the guide)" (`ace-cover-input-math.md:347-348`).
- **Replace:** "ACE takes swing from the guide, not from the caption. How much arrives depends on the band: our jazz guide at 1.39 gave 1.45 with the full band, 1.15 with the carved one and only 1.08 with the voice alone (see [the mix](mix.md))."

### M6. mix: what the smoothing is and what it is for
> "`voice` is smoothed over 9 frequencies and 50 ms on both sides, so the gain does not flutter."

- Over frequency it is an average of power. Over time it is a **maximum**: the loudest value within ±48 ms (`maximum_filter(uniform_filter(V ** 2, size=(9, 1)), size=(1, 19))`). The reason in the code: "so consonant edges count" (`guide.py`, `CARVE_TIME_REACH`).
- The direction matters: a maximum lets *more* band through near a loud voice, and carves a little before and after the voice. The value in the tables is this one: at 422 Hz the raw voice is 19.5, the table says 10.25.
- **Replace:** "`voice` is not the raw cell. It is the average power over 9 neighbouring frequencies, and then the loudest value within 50 ms on both sides, so that the short edges of consonants count too."

### M7. mix: the five tones
> "We worried that ACE copies those five steady tones. It does not: the 5.4 kHz tone stands 29 dB above its surroundings in the guide and 2 dB in the covers, the same as at a control frequency."

- One tone is quoted for five. In `mix/cymbal.json` the 4.4 kHz tone stands 11.8 dB up in the guide and **6.8 dB** in the jazz covers, against −0.7 dB at the control (English 6.1 against −1.7, blues 4.2 against 0.6). `findings.md:112` claims only "the three highest".
- It may be music and not the cymbal: 3949 Hz, which is not a cymbal tone, is also 5.6 dB up. The test cannot tell for the two low tones.
- **Replace:** "For the three highest tones it does not: the 5.4 kHz tone stands 29 dB above its surroundings in the guide and 2 dB in the covers, the same as at a control frequency. The two lower ones (3.2 and 4.4 kHz) we cannot judge, because the music has its own energy there." Also mark "ACE brings its own cymbals" *(inferred)*.

### M8. mix: "both are good" without the bass
> "Without the bass both are good, so our jazz guides have no bass: ACE adds its own."

- The source calls it "only marginally": 0.705 against 0.647 is "inside the seed spread", and the 1.36 "may be reading ACE's own bass" (`ace-cover-input-math.md`, *Bass out from under the singing*).
- **Replace:** "Without the bass the swing measure comes back (1.36), though part of it may be the bass that ACE adds itself. The words did not get worse; 65 against 71 % is within seed noise."

### M9. latent: "the decoder does not try to copy the wave"
> "The ear hardly notices, because the decoder does not try to copy the wave. It writes a new wave with nearly the same spectrum"

- It does copy the wave where most of the music is. Error against signal per range (`p4.out`): 300-1000 Hz 18.1 dB (likeness 0.99), 1-4 kHz 7.9 dB (0.92), 4-8 kHz −2.3 dB (0.24), 8-16 kHz −1.6 dB (0.01). The 6.7 dB comes mostly from above 4 kHz, where the guide's cymbal is.
- No listening test is cited for "the ear hardly notices".
- **Replace:** "The copy is uneven. From 300 to 1000 Hz it follows the wave closely (error 18 dB below the signal). Above 4 kHz it writes a new wave with a similar spectrum, and there the two waves have almost nothing in common. Our loud cymbal sits there, so it spoils the total."

### M10. latent: "a typical cell differs by 3.4 dB"
- No script in the repo writes `spectrum_db`; `trace_vae.py` does not calculate it. The number depends on which cells count: 0.7 dB for cells within 30 dB of the loudest, 3.1-4.0 within 50 dB, 7.9-8.4 for all cells (`p6.out`).
- **Replace:** "a typical cell among the louder ones (within about 50 dB of the loudest) differs by 3-4 dB." And add the calculation to `trace_vae.py`.

### M11. latent: why the cloud is thin
> "ACE's authors say why: for the last 100,000 training steps they removed the loss that keeps the cloud wide *(source)*."

- They say they removed it (`acestep15-pdf.txt:171-173`), and give sharper sound as the reason. They do not say it made the cloud thin. A very small weight before that (Stable Audio Open: 1e-4) would do the same.
- **Replace:** "A likely reason *(inferred)*: for the last 100,000 training steps ACE's authors removed the loss that keeps the cloud wide *(source)*."

### M12. latent: "Its loss only compares latents"
- The paper adds two more: a judge network on latents in the shortening to 8 steps, and a reward from the model's own word-to-time attention maps (`acestep15-pdf.txt:250-270`). Both still work without sound, so "never heard a sound" stands.
- **Replace:** "All its training signals live in the latent or inside the network: the flow loss, a judge of latents, and a reward for clear word timing *(source)*."

### M13. mix: order in the diagram
> diagram: "add → peak to 0.89 → clearance 6 dB?"

- The code checks the clearance on voice and band **before** they are added (`clearance(voice, band)`, then `mix = norm(voice + band)`). After adding, the two cannot be measured apart; that is the chapter's own point.
- **Replace:** voice and carved band → clearance → yes: add → peak to 0.89 → guide.

## Minor

1. **score**, "Our rule makes swing gentler as the tempo rises": only above 100 bpm. From 100 down to 80 it falls to 1.0, no swing (`feel.py:26`). Add: "Below 100 bpm it fades out again: at 80 there is none."
2. **score**, "because the voice sits better there": the recorded reason is ACE's Russian voice, which misses notes below about E4, so the recipe puts the middle note at G4. Say: "because ACE's Russian voice misses low notes (see the table below)."
3. **score**, "sung at pitch only 6-15 % of the time": the source gives a hit rate of notes (`ace-ru-cover-noised-start.md:31`). Say: "only 6-15 % of the low notes were on pitch".
4. **score**, "Then the chord changes to B7, and «ки» falls to F#": B7 starts at beat 14, «ки» at 14.63, so the G also sounds over B7 for 0.63 beats, where it is again a semitone over the F#. Say: "The chord changes to B7 while the G still sounds; then «ки» falls to F#."
5. **score**, "Words per second … the same guide at 60 or 90 bpm": stretching also shortens each vowel, and the source says the two are not separated (`long-vowels-and-barks.md`, *Long syllables*). Say so in the row.
6. **singer**, "7 + 4 = 11 frames, 128 ms": the real lengths are 83.3 + 50.2 = 133.5 ms, which is also 4.111 − 3.977. Frames are rounded. Say: "about 130 ms".
7. **singer**, "At 4.34 s": frame 224 starts at 4.346 s (`p2.out`). Say 4.35 s, three times in the chapter (pitch, samples; the vowel's middle is 4.345).
8. **singer**, "shapes it with small filters until its mel fits the picture": there is no loop at work time, only in training. Say: "shapes it with small filters, in one pass; in training they were set so that the mel fits."
9. **singer**, the 0.82: the cause given is supported (one cent of shift over the whole phrase drops the likeness to about 0), but the vocoder also draws noise: the same input twice gives 0.998. Mark the cause *(inferred)* or cite `p2`.
10. **singer**, "Vibrato … because a wobble from the start sounds nervous": no source in the script; it cites Saitou 2009 for rate and depth only. Mark as our choice. "23 cents deep" is to each side.
11. **mix**, "look at each of the 269": each range uses only windows where the voice is loud enough in it: 254, 244 and 261. The 100 % is of 261.
12. **mix**, "The piano comes in at half its level": it is the piano without bass notes, brought to the level it has in the full piano at peak 0.89, then halved (`nobass_guide.py`). One half-sentence is enough.
13. **latent**, "the middles are around 1": they lie on both sides of zero, with a typical size of 1. Say: "the middles have a typical size of 1".
14. **latent**, snake: the inventors' formula has one number, x + sin²(ax)/a (`snake-pdf.txt:172`). The version with a separate β comes from the BigVGAN code (`autoencoder.py`, comment). Say: "This version has a second learned number, β."

## Checked and right

- **score:** beat arithmetic, order (intro, swing, delay), swing map r/(1+r), 1.436 and 0.5895, delay 0.044 beats, clock shift of one bar, Hz formula, transposition, chord tones, 41 ms, the note table against `score.json`, the electro-swing, low-note, tempo and blues rows against their documents, the step rule (`staged.py:1128`).
- **singer:** network sizes (3.8 / 5.9 / 11.8 / 51.1 / 14.2 M, readers 13.6 M), 314 frames and 160,768 samples, natural-log mel, ln(1 + f/700) and weight · x + bias, condition as a sum, 30 % noise and 20 steps (depth capped at 0.3), scoop (−1.19 semitones at 4.195 s), glide, loss 0.2 for the rough picture, frozen chain, last-row logic of the mel table, shallow diffusion source.
- **mix:** all levels; the ride is the cause at 3-8 kHz (ride −23.4 dB, piano −53.9, hat −58.9); drums 6 dB under the voice; −46 dB; overlap explains 0.10 against 0.08; STFT numbers; gate numbers; rebuilt guide equals the file; the five-arm table and the 9 / 82 % against the document; "8 of 8" holes against none (jazz v2 arms).
- **latent:** all shapes and strides, 1920, 60 times, sizes 84.3 / 84.4 M, first filter (14 products plus bias), snake arithmetic, 90 % of the *energy* between 4.30 and 4.40 s (68 % inside the frame), reach (hard limits 3.99-4.69 s; the chapter's 4.03-4.67 is at 1/1000 of the peak), last encoder layers see about 0.55 s, channel 29 seven times channel 41, three training forces against Stable Audio Open.
