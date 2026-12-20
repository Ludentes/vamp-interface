# Music theory, mathematical theory and Wyschnegradsky: what the song pipeline can use

## Summary

- **Most of the theory is not worth wiring in.** The parts that pay off are cheap, deterministic **checkers and rankers** on the song spec. Learned "theory losses" are not among them. No GPU work is needed until we fine-tune a spec drafter, if we ever do.
- **Three items are clearly worth building:**
  - a spec validator (key, range, syllables, tempo map);
  - a text-setting checker that aligns lyric stress with metric stress, for EN and especially RU, which also feeds stress into OpenUtau;
  - a score-to-performance renderer that turns rubato into a shared tempo map.
- **Pianist Transformer** (Apache-2.0, ICML 2026, 135M parameters) can export a performance as a MIDI tempo track. That export is a direct source for the spec's rubato tempo map [web].
- **A Wyschnegradsky quarter-tone branch is feasible with our current renderers and needs almost no new code.** In order of evidence:
  - DiffSinger in OpenUtau takes cents per note: verified by reading the code, not by rendering.
  - Wyschnegradsky's own method, two pianos tuned a quarter-tone apart, maps onto two sfizz channels: an inference from the code, not tried.
  - RVC keeping the quarter-tones is an inference only.
  - Nothing generates it: no usable generative model for this music exists. The spec would be hand-written or rule-generated. Cost: about one extra day on top of the 12-tone symbolic spike. The real risk is aesthetic (it can sound out of tune), not technical.

Claims are marked [web] (a saved source), [code] (read in a cloned repo), [computed] (worked out here) or [inference]. [background] means general knowledge I did not re-read this session; for those I give canonical URLs.

---

## Ivan Wyschnegradsky

### His system
- **Microtonal divisions.** Most of his work is in quarter-tones (24 equal divisions of the octave, 50 cents). He also wrote in third-tones (18 divisions), sixth-tones (36) and twelfth-tones (72) [web: https://en.wikipedia.org/wiki/Ivan_Wyschnegradsky].
- **Two pianos a quarter-tone apart.** All his early microtonal work used two pianos tuned a quarter-tone apart. He argued that "two pianos of the same make, tuned correctly, sound like one instrument". Zarathoustra and Cosmos use four pianos, two tuned a quarter-tone higher [web: same].
- **Pansonority.** This is the mystical premise that music cuts sounds out of a continuum. His evidence was that the 11th, 13th and 14th partials sit about a quarter-tone away from 12-tone equal temperament [web: same]. It is a philosophy, not an algorithm.
- **Manual of Quarter-Tone Harmony (1932).** It systematises the microintervals under idiosyncratic names. For example, a major third lowered by a quarter-tone is "neutral" and a fourth raised by a quarter-tone is "major" [web: same]. This is formal enough to be an interval-naming table.
- **Cycles and non-octave spaces.** The 1972 "Ultra-chromatisme et espaces non-octaviants" builds scales by extending interval cycles. His "tridecatone quasi-diatonic" scale compresses a cycle of "major fourths" (11 quarter-tones) the same way the diatonic scale compresses a cycle of fifths. Non-octave spaces repeat at an interval other than the octave, for example the major seventh, and come in "regimes" [web: Beaulieu, https://ex-tempore.org.yakubmusic.com/beaulieu/BEAULIEU.htm].
- **The 13-tone scale is computable.** Thirteen consecutive members of the 11-step cycle in 24-EDO give {0,1,3,5,7,9,11,12,14,16,18,20,22} quarter-tones. The steps are eleven of 2 and two of 1, so it is the exact two-step-size analogue of the diatonic scale (5 large + 2 small) [computed].
- **Colour wheels and mandalas.** These map the 12 pitches to colours, with microtones as shades [web: wiki]. They are a visualisation only, with no generative or checking content.

### What can be computed
- Scales as a generator plus a period: the 13-tone scale, any non-octave "regime" with period ≠ 1200 cents. These are pitch sets in cents and slot into the spec validator's in-scale check [inference].
- The interval-naming table, as a lookup [inference].
- Pansonority and the colour mandalas: not computable in any way that helps.

### Encodings and tools for his tunings
- **Spec format.** MusicXML carries quarter-tone accidentals (`alter 0.5`). music21 parses quarter-tone accidentals and microtones in cents [code: `music21/pitch.py`].
- **MIDI from music21.** music21's MIDI writer gives each cent-shifted note a free channel and inserts pitch-bend messages [code: `music21/midi/translate.py`, `assignPacketsToChannels`].
- **sfizz library.** It has Scala `.scl`/`.kbm` support through the Surge tuning library: `sfizz_load_scala_file`, root key, tuning frequency [code: `sfizz/src/sfizz.h:214-280`, `Tuning.cpp`].
- **sfizz_render CLI.** It has **no tuning flag**. It does map every MIDI channel to its own synth (`--channel-sfz`) and applies pitch-wheel messages per channel [code: `clients/sfizz_render.cpp:44-66, 99-113`].
- **sfizz bend range.** The default bend range is 200 cents [code: `Defaults.cpp:129`].
  - So a constant +2048 bend on one channel gives +50 cents. That is Wyschnegradsky's second piano, with no bend changes while notes ring [inference].
  - The other route is a wrapper `.sfz` that includes Salamander with `tune=50`; sfizz parses `pitch`/`tune` [code: `Region.cpp:907`].
  - Whether Salamander's SFZ overrides `bend_up` is unverified.
- **Avoid music21's per-note dynamic bends under sustain pedal.** Notes held by CC64 keep ringing on a channel that then gets re-bent. music21 tracks overlap by note duration only [code + inference].
- **Pianoteq.** It loads Scala `.scl`/`.kbm` and is an MTS-ESP client, with a "continuous retuning" option [web: https://forum.modartt.com/viewtopic.php?id=10259 , https://forum.modartt.com/viewtopic.php?id=5754]. It is commercial, and I could not confirm which edition has it.
- **Standards.** The MIDI Tuning Standard, MPE and MIDI 2.0 per-note pitch all exist [web: wiki-mts, wiki-mpe, midi.org/midi-2-0 saved]. None is needed for a fixed 24-EDO piano, because two statically bent channels suffice.
- **OpenUtau.**
  - Each note has a `tuning` field in cents, and `AdjustedTone = tone + tuning/100` [code: `OpenUtau.Core/Ustx/UNote.cs:28,39`].
  - It is exposed in the Note Properties UI [code: `NotePropertiesViewModel.cs:23`].
  - `AdjustedTone` feeds **DiffSinger's pitch predictor as float `note_midi`** [code: `DiffSingerUtils.cs:157-198`, `DiffSingerPitch.cs:201`].
  - Discussion #921 proposed this [web: https://github.com/stakira/OpenUtau/discussions/921]. It is in master at `3e6360b`.
- **openvpi DiffSinger CLI.** It parses notes with `librosa.note_to_midi(..., round_midi=False)`, so "C4+50" works [code: `inference/ds_variance.py:120`].
  - The acoustic model follows any f0 curve.
  - The pitch predictor was trained on 12-tone singing and may pull quarter-tones toward semitones [inference]. A hand-drawn pitch curve is exact.
- **RVC.** f0 reaches the NSF vocoder continuously. The coarse pitch embedding has 256 bins over 50–1100 Hz, roughly 20 cents per bin on average, so quarter-tones should survive [inference].
- **Bohlen-Pierce and other xenharmonic scales** are just more Scala files [web: wiki-bohlen-pierce saved].

### Generative models for microtonal music
- **PerFormer (NIME 2026)** is a Transformer for monophonic Persian melodies, with tokens for the koron and sori quarter-tone accidentals. Its data was augmented by microtonal transposition, and its baseline was a Markov chain [web: https://nime.org/proc/nime2026_30/].
- **Hirai et al., CMMR 2023** is a dataset of 100 hand-made microtonal pieces in N-EDO tunings [web: https://zenodo.org/records/10113964].
- Nothing else is relevant for harmony, piano or song.

**Verdict:** no model will draft a Wyschnegradsky-style spec. It has to come from us, from rules (the 13-tone scale and cycle regimes) or from an LLM writing quarter-tone MusicXML, checked by the validator [inference].

### Feasibility and cost of a microtonal branch
- **Piano.** Two channels, one statically +50 cents.
  - About 2 hours: spec → MIDI channel split → `sfizz_render --channel-sfz`.
  - Main risk: two sample sets beating on unisons, which is also true of real twin pianos.
- **Voice.** Set `tuning` in cents on OpenUtau notes, or hand-draw pitch. About 2–4 hours, mostly checking whether the pitch predictor snaps.
- **RVC.** No change expected; verify by measuring f0 deviation from the score in cents.
- **Checks.** The in-key and intonation checks need a cents grid instead of semitone pitch classes. About 1 hour.
- **Total.** About 1 day once the 12-tone spike works. Do it as a branch after that spike, not before.

---

## Mathematical music theory: what each offers a generator or checker

- **Pitch-class set theory (Forte; Lewin's GMIT)** [web: wiki-set-theory-music, wiki-gmit]. It gives labels: prime forms and interval vectors. In a tonal nocturne it adds nothing a Roman numeral doesn't. It is useful only to describe Wyschnegradsky sets. Low value.
- **Neo-Riemannian theory and the Tonnetz** [web: wiki-neo-riemannian, wiki-tonnetz].
  - The P, L and R transforms and chromatic mediants are in music21's `analysis/neoRiemannian.py` (`L`, `P`, `R`, `isNeoR`, `isChromaticMediant`, hexatonic systems) [code].
  - Generator use: propose chromatic-mediant reharmonisations in the chord track, which is Romantic idiom.
  - Tonnetz embeddings in learned models have weak evidence. Chuan & Herremans (AAAI 2018) report more tonally stable and more patterned output than piano-roll input, on their own dataset, with no replication found [web: AAAI 11880 saved].
- **Tymoczko's voice-leading geometry** [web: Science 2006 saved, tymoczko-science-2006].
  - Chords are points in an orbifold, and the size of a voice leading is a distance.
  - Concretely usable: the minimal taxicab distance between successive voicings, minimised over permutations, is a smoothness metric. It also gives an **auto-voicer**: chord track in, inner and left-hand voicings out, minimising voice-leading size [inference]. About 50 lines.
- **Mazzola's topos-theoretic framework** [web: wiki-mazzola]. No machine-usable payoff for us. Skip.
- **DFT of pitch-class sets (Quinn, Amiot, Yust)** [web: Yust's review of Amiot, tonalDist, Wavescapes].
  - The fifth coefficient measures how diatonic a set is, and its phase gives the key region. The fourth and third coefficients measure octatonic and hexatonic qualities.
  - Use: a per-bar tonal-stability and modulation curve for the checker, which can also flag unwanted key drift.
  - Tools:
    - TIVlib (Python, MIT, small: 56 stars, last push 2024-09) [web: gh-aframires_TIVlib].
    - Wavescapes (Python, DCML) [web].
    - the R package musicMCT `dft` [web].
  - The DFT itself is a few lines of numpy.
- **Tuning maths** (just intonation, lattices, equal divisions, Bohlen-Pierce) [web: wiki-just-intonation, wiki-equal-temperament, wiki-bohlen-pierce]. Relevant only to the microtonal branch. Scala files, generator/period scales and a cents grid are all we need.
- **Euclidean rhythms (Toussaint 2005)** [web: Toussaint PDF saved]. Maximally even onset patterns. Little use for a nocturne; at most a variety source for accompaniment patterns.
- **Metric weights (Lerdahl & Jackendoff's GTTM metrical grid)** [web: wiki-gttm].
  - Directly useful: per-note metric strength from the meter is half of the prosody checker.
  - partitura's `make_note_feats` includes a `metrical_feature` [web: partitura musicanalysis docs].
- **Expectation models.**
  - IDyOM gives information content and entropy per note, learned with variable-order models over multiple viewpoints [web: Pearce 2018 review, PMC6849749].
    - The main version is Common Lisp, GPL-3.0, alive but small (74 stars, last push 2026-10) [web: gh-mtpearce_idyom, idyom-wiki].
    - IDyOMpy is GPL-3.0, small (51 stars, last push 2025-08) [web].
    - Use: an information-content profile of the melody as a "not too predictable, not random" band. Medium cost, moderate value.
  - Huron's ITPRA is conceptual, with no tool. Pages failed to save (404).

## General music theory as computable rules

- **Voice leading.** music21's `VoiceLeadingQuartet` has `parallelFifth`, `parallelOctave`, `hiddenFifth`, `hiddenOctave`, `voiceCrossing`, `voiceOverlap` and `isProperResolution`. `figuredBass/checker.py` has `parallelFifths`, `hiddenFifths` and `voiceCrossing` over a whole score [code: music21-files].
  - Apply these to the **outer voices only** (vocal melody against bass).
  - Chorale rules over-flag arpeggiated left-hand texture [inference].
- **Functional harmony.**
  - Krumhansl key estimation is in partitura (`estimate_key`) and music21 (`analysis/discrete.py`) [web/code].
  - Roman numerals are in music21 `roman.py` / `romanText`, and harmonic function in `analysis/harmonicFunction.py` [code].
  - Check: the notes of each bar are consistent with the chord-track Roman numeral, and cadences close each phrase.
- **Schenkerian-inspired reduction.**
  - music21 has `analysis/reduceChords.py` and `reduction.py`. partitura has tonal tension (cloud diameter, momentum and tensile strain, from Herremans and Chew's spiral array) [code/web].
  - Automatic Schenkerian analysis is research-grade. Use tension curves as a descriptive check (tension rises toward a climax, then falls), not as a constraint [inference].
- **Form and phrase structure.**
  - Encode the form labels in the spec (A, A′, B, A″, coda), with phrase lengths in bars.
  - Checks: phrase ends coincide with lyric line ends and rests; repeated lyric structure gets similar pitch contour. ReLyMe's "structure reward" formalises the latter [web: ReLyMe 2207.05688].
- **Prosody and text-setting.** This is the most valuable rule family for us.
  - **The rule:** stressed syllables go on metrically strong positions or are lengthened; unstressed function words go on weak ones; melodic pauses align with line or phrase breaks.
    - ReLyMe implements strong/weak and pause alignment as decoding rewards [web: relyme-2022 §3.2].
    - Italian pop data shows stress retraction onto downbeats in 86% of cases [web: Di Prete 2024 saved].
  - **Russian:** stress is free and mobile, and homographs exist (зáмок / замóк), so a stress model is needed.
    - **ruaccent** (MIT, active: 248 stars, last push 2026-11) [web].
    - **silero-stress** (MIT, active) [web].
    - A Russian poetry scansion tool picks the stress variant that best fits the meter [web: arXiv 2502.20931].
  - **OpenUtau's DIFFS RU phonemizer.** It has distinct stressed and unstressed vowel phonemes (`a`/`aa`, `i`/`ii`, `oo`, `uu`, `yy`…). Its G2P is a CMU Sphinx dictionary with an ONNX fallback and does not resolve stress from context [code: `DiffSingerRussianPhonemizer.cs`, `G2p/RussianG2p.cs`].
    - So stress from ruaccent should drive phoneme overrides. This addresses the design doc's "Russian stress" risk directly [inference].
  - **English:** lexical stress from CMUdict, for example via g2p_en (Apache-2.0, dormant since 2023) [web: gh-Kyubyong_g2p] [background]. prosodic is GPL-3.0 and active [web].
- **Chopin-nocturne idioms.**
  - Left-hand broken chords under a right-hand "vocal" melody, heavy pedal, bel canto influence and counterpoint [web: wiki-chopin-nocturnes].
  - Chopin's rubato: the melody lingers or anticipates while the accompaniment stays steady [web: wiki-tempo-rubato].
  - Harmonic vocabulary [background]:
    - secondary dominants;
    - Neapolitan and augmented-sixth chords;
    - chains of diminished sevenths;
    - chromatic mediants;
    - fioriture written as irregular runs (11:8 and similar).
  - **Pipeline consequence** [inference]:
    - Global rubato goes into the shared tempo map.
    - Melodic rubato should be **local vocal onset offsets against a steady left hand**, not tempo changes.
    - The onset-agreement check therefore needs a tolerance window for the vocal (on the order of ±80 ms, to be tuned), but a strict one for the left hand.

## Tools: licence and maintenance

| Tool | Licence | State (GitHub, 2026-12-20) | Use for us |
|---|---|---|---|
| music21 | BSD-3 | active, 2657★, push 2026-12-19 | spec parsing, quarter-tones, voice-leading checks, Roman numerals, neo-Riemannian transforms, microtonal MIDI |
| partitura | Apache-2.0 | active, 387★, 2026-12-07 | key, spelling, voices, metrical features, tonal tension |
| MusPy | MIT | alive, 531★, last push 2026-03 | metrics: `pitch_in_scale_rate`, `scale_consistency`, `pitch_class_entropy`, `groove_consistency`, `empty_beat_rate`, `polyphony` [code: muspy-metrics-code] |
| IDyOM | GPL-3.0 | small, alive (74★) | melodic information content; Lisp |
| IDyOMpy | GPL-3.0 | small (51★), 2025-08 | Python port |
| Humdrum: humdrum-tools / humlib | none stated / BSD-2 | humdrum-tools dormant (2025-01); humlib small (39★) but active | skip; music21 covers what we need |
| ms3 | GPL-3.0 | small (59★), active | DCML MuseScore parsing (README fetch 404) |
| DCML ABC / romantic_piano_corpus / chopin_mazurkas | CC BY-NC-SA 4.0 | small, active | harmony-annotated reference, Chopin mazurkas only, no nocturnes; non-commercial |
| When in Rome | CC BY-SA | 99★, 2026-05 | Roman-numeral analyses including OpenScore Lieder |
| OpenScore Lieder | CC0 | 76★, 1,352 MusicXML songs, 167 composers, 2 by Chopin | voice + piano + lyrics reference corpus for calibrating the text-setting checker |
| ASAP | CC BY-NC-SA 4.0 | 288★ | aligned scores and performances; Chopin: 34 scores, 289 MIDI performances |
| ATEPP | CC BY 4.0 (README) | 61★, dormant since 2024-08 | transcribed performances |
| TIVlib | MIT | small (56★), 2024-09 | DFT tonal interval vectors |
| ruaccent / silero-stress | MIT / MIT | active | Russian stress |
| Pianist Transformer | Apache-2.0 code and weights | 79★, ICML 2026 | score → expressive performance with tempo-track export |
| VirtuosoNet | Apache-2.0 | 132★, push 2026-12 | older rendering baseline |
| ScorePerformer | "other" | 44★, 2025-03 | rendering, check licence |
| Basis Mixer | GPL-3.0 | dormant (2024-04) | skip |
| NotaGen | MIT code | 1256★, last push 2025-04 | ABC classical piano drafting by period/composer prompts (pretrained weights are not conditional) |
| midi-miner | GPL-3.0 | dormant (2024-06) | tension; partitura covers it |

## How theory gets used in generation, and what the evidence shows

- **Hand-written theory rewards for RL (RL-Tuner, Jaques 2016).**
  - On theory metrics: "notes not in key" fell from 28.7% to 0.6–1.0%, resolved leaps rose from 52% to about 90%, excessive repeats fell from 63% to about 0% [web: rl-tuner table].
  - Listeners preferred it, but the rewards were toy rules on monophonic melodies.
- **Verifier rewards with GRPO (MusicRLVR, arXiv 2609.23665).**
  - Llama-3.1-70B meets 0.630 of single-constraint ABC requests but only **0.044** of four-constraint ones.
  - 300 GRPO updates on verifier rewards (a validity gate, graded per-family credit and an all-satisfied bonus) raise Qwen3-4B from 0.160 to 0.797 on mixed constraints [web].
  - Lesson for us: **LLM-drafted specs must be gated by a validator.** Best-of-N with the validator is the zero-training version.
- **Learned rewards: NotaGen's CLaMP-DPO and SMART.**
  - NotaGen's CLaMP-DPO improves musicality without rules [web].
  - SMART (an audio aesthetics reward) warns that over-optimisation "dramatically reduces diversity" [web].
  - Not needed for a single song.
- **Lyric-to-melody constraints at decoding time (ReLyMe).**
  - Soft per-step rewards (tone, rhythm and structure) beat hard constraints, conditioned training and re-ranking [web: relyme Table 5].
  - Overall score 3.16 versus 2.85 for the base model. Intelligibility 3.39 versus 2.94.
  - **Re-ranking alone already lifted intelligibility to 3.32.**
  - This is the strongest evidence for our use case: re-rank or edit with a prosody score.
- **Grammar-constrained decoding.** It guarantees syntax (for example valid ABC), but it skews the model's distribution [web: Grammar-Aligned Decoding, 2405.21047]. Since we edit specs by hand or re-rank them, a parser gate is enough.
- **Tonnetz and geometry embeddings.** Weak, single-source evidence (above).
- **Evaluation metrics.** MusPy's metrics are descriptive statistics [code]. They are useful as regression checks between spec versions, not as quality judges [inference].

---

## What we can use (ranked by value for cost)

1. **Spec validator: a hard gate.** Low cost, about half a day.
   - Reads the spec (MusicXML or MIDI plus sidecar).
   - Outputs pass/fail plus a list of violations:
     - every vocal note has one syllable;
     - melody within the singer's range and in the key or scale (a cents grid in the microtonal branch);
     - a tempo map and meter are present;
     - chord track versus bar notes: chord tones on strong beats;
     - phrase ends fall on lyric line ends.
   - Uses music21 and partitura.
   - Plugs in before any render, and as the best-of-N filter for spec drafts from an LLM, YuE2 or NotaGen.
   - Evidence: MusicRLVR (above).
2. **Text-setting checker plus stress injection, EN and RU.** Low-medium cost, about 1 day.
   - Reads lyrics per note and the meter.
   - Computes lexical stress (ruaccent or silero-stress; CMUdict) and a metric weight per note (a GTTM-style grid or partitura's `metrical_feature`).
   - Outputs:
     - a per-syllable score: stressed syllable on a strong beat, or longer or higher than its neighbours;
     - pause and line-break alignment;
     - warnings;
     - **stress-resolved phoneme overrides** for OpenUtau's DIFFS RU (`aa`/`oo`… for stressed vowels).
   - Plugs in at spec authoring (as an edit hint) and before the OpenUtau render.
   - Calibrate thresholds on OpenScore Lieder (CC0).
   - Evidence: ReLyMe; OpenUtau code.
3. **Expressive tempo map from Pianist Transformer.** Medium cost: a 2–4 hour spike, GPU optional at 135M parameters.
   - Reads the flat piano score MIDI.
   - Outputs performance MIDI and an "editable" MIDI whose tempo track carries the timing deviations.
   - **That tempo track becomes the spec's tempo map.** OpenUtau imports MIDI tempo maps [code: `Format/MidiWriter.cs:64-151`], so the singer follows the same rubato.
   - Velocities and pedal from the model go to sfizz.
   - Risk, to verify in the spike: whether a very dense tempo map is musical for the vocal. Mitigation: smooth it to beat level, and keep the vocal's melodic rubato as local offsets.
   - Evidence: it beats VirtuosoNet and ScorePerformer on ASAP [web: Pianist Transformer paper, README, HF card].
   - Fallback: a hand-coded rule (phrase-arch tempo plus final ritard), KTH Director Musices style [background].
4. **Auto-voicer and smoothness score (Tymoczko).** Low cost, about half a day.
   - Reads the chord track and the left-hand pattern template.
   - Outputs the voicing sequence that minimises voice-leading size, plus a per-transition smoothness metric.
   - Plugs in when generating the piano part from a chord sheet.
   - Pairs with the outer-voice parallel fifth and octave checks from music21 `voiceLeading`.
5. **Composite spec ranker.** Low cost once items 1 and 2 exist.
   - Inputs: validator pass, prosody score, MusPy `scale_consistency` and `pitch_class_entropy` within a band, and optionally an IDyOM information-content band.
   - Outputs a scalar score for best-of-N over spec drafts.
   - Do not train on it, given the diversity collapse in SMART.
6. **Tonal curve via DFT or partitura tension.** Low cost, low-moderate value.
   - Outputs a per-bar diatonicity and key-phase curve and a tension curve. Flags unintended key drift and checks the climax shape.
   - Plugs into the post-render analysis report.
7. **Neo-Riemannian reharmonisation proposals.** Low cost, creative value.
   - Uses music21 L/P/R and chromatic mediants to offer Chopin-flavoured alternatives to the chord track at section boundaries. Human-picked.
8. **IDyOM melodic expectancy.** Medium cost (Lisp, GPL), moderate value. An analysis-only metric. Defer.
9. **Microtonal (Wyschnegradsky) branch.** About 1 day, after the 12-tone spike succeeds.
   - Spec in quarter-tone MusicXML. The 13-tone quasi-diatonic scale or cycle regimes can be generated from rules.
   - Piano: two sfizz channels, the second statically +50 cents (Wyschnegradsky's own twin-piano method).
   - Vocal: OpenUtau per-note `tuning` in cents feeding DiffSinger.
   - RVC unchanged.
   - Validator on a cents grid.
   - Feasible; the risks are aesthetic, and the pitch predictor may snap to semitones.
10. **Skip:** Mazzola topos theory, Forte set classes (except for describing microtonal sets), Euclidean rhythms, Tonnetz-embedding model training, and theory-reward RL training.

---

## Files written

Archive root: `/home/newub/w/vamp-interface/docs/research/sources/2026-12-20-music-theory/`

- **`progress.md`:** milestone log.
- **`web/`** (written by `save_source.py`): `raw/`, `text/`, `cards/` and `fetch-log.jsonl`, with 105 fetch entries, 95 OK and 10 failed (all logged).
  - Failed: Beaulieu original page (HTTP 521; the mirror saved), xen.wiki Anamark (403), Wiley IDyOM PDF (403; the PMC copy saved), ITPRA and EDO Wikipedia pages (404), ms3 README (404), music21 voiceLeading docs page (404), and two placeholder "skip" URLs.
  - Caveats on saved pages:
    - `leroux-circuit-2019` logged as 200 but is an Anubis bot-challenge page, not the article.
    - `pianoteq-microtuning` saved a "page not found" page.
    - `hirai-microtonal-dataset-cmmr2023` is a PDF served as octet-stream and saved with a `.txt` extension. I added `text/hirai-microtonal-dataset-cmmr2023.pdftext.txt` and `cards/hirai-microtonal-dataset-cmmr2023.note.json`.
  - `web/raw/openscore-lieder-tree.txt`: file tree of the OpenScore Lieder repo.
  - GitHub API metadata JSON for every tool in the table (`gh-*` slugs).
- **`repos/SHAS.txt`** and shallow clones:
  - `sfizz` @ 8f58bd97, `OpenUtau` @ 3e6360b2, `DiffSinger` (openvpi) @ 17d8140b.
  - `music21-files/`: selected files at eae8bb31 (`voiceLeading.py`, `checker.py`, `neoRiemannian.py`, `harmonicFunction.py`, `discrete.py`, `pitch.py`, `midi_translate.py`).
  - **The clones contain `.git` directories.** Remove them, or gitignore `repos/`, before committing, or git will record them as embedded repos.
- Scratch: `/tmp/claude-1000/s/252943243175/scratchpad/lieder_tree.txt`, also copied into the archive.
- **Not written:** no `report.md`, because of the subagent report-file limit. This handback is the report, and the caller should save it as `report.md` in the archive root.
