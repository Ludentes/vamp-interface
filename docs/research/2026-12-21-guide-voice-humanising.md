---
status: live
topic: music-generation
---

# Humanising the guide voice: the flat pitch line is ours, and the fix order

Full report and sources: `docs/research/sources/2026-12-21-guide-voice/report.md` (about 40 saved sources, raw
copies git-ignored; probe `probe/pitch_motion.py`, output `probe/pitch_motion_baseline.txt`). Follows
`2026-12-21-synthetic-voice-in-covers.md`.

## Main finding

- The guide's flat pitch line comes from our harness, not from the voicebank. Awata ships a DiffSinger pitch model
  (`dspitch/pitch.onnx`, expressiveness curve `pexp` 0-100), but OpenUtau runs it only through "Load rendered pitch"
  or live pitch mode, and our headless renderer (`scripts/music_symbolic/ou_headless/Program.cs`) calls neither. Every
  guide so far is OpenUtau's raw base pitch: in `final_v3/builds/v3b_en_r1f/openutau/vocal.ustx` all 194 notes have
  vibrato length 0, default glides and an empty PITD curve.
- Measured (CPU probe, single takes, indicative), held notes of 300 ms or longer:

| audio | in-note pitch movement, median | held notes with vibrato |
|---|---|---|
| Awata guide | 1.4 cents | 0% |
| ACE plain takes | 13-17 cents | 38-41% |
| ACE K=2 cover | 4.4 cents | 16% |

  The K=2 cover copies the flat line, confirming the diagnosis.
- Awata's acoustic model has tension, breathiness, energy and voicing off and no variance model, so only voice colour,
  key shift and `pexp` act on it. Oktyabrina and Daisuke (installed locally) have tension and voicing.

## Ranked plan

1. **P1: Awata with its pitch model on.** `LoadRenderedPitch` per voice part in `Program.cs`, behind an edits key
   (`{"load_rendered_pitch": true, "curves": {"pexp": 100}}`); arms pexp 100 and 60. CPU, no new licence, same voice.
2. **P2: randomised vibrato and overshoot on held notes,** only if P1 leaves fewer than about 30% of held notes with
   vibrato (rate 4.8-6.3 Hz, extent 41-65 cents, Saitou 2009).
3. **P3: zero-shot singing voice conversion of the P1 guide into ACE's own voice** (reference: separated vocal of an
   ACE plain take; nobody copied). SoulX-Singer-SVC first (Apache-2.0, active), Seed-VC second (archived, GPL-3.0).
   They keep pitch and timing, so they fix timbre only and must follow the pitch fix.
4. **P4: Oktyabrina as the Russian guide singer** (commercial use allowed; check the vocoder licence first).
5. **P5: SoulX-Singer score mode** with an ACE-voice prompt, English only.
6. Rejected: WORLD/PSOLA pitch surgery (buzz ACE would copy), Synthesizer V 2 (no free edition, no Linux, no batch),
   YingMusic-Singer and Vevo1.5 (non-commercial weights), so-vits-svc (archived, AGPL), NNSVS (stale), RVC and DDSP-SVC
   (need 10+ minutes of a voice).

## Studio chain, revised by the research

Helps: humanising the pitch line; narrow cuts at the 2-5 kHz resonances of vocoded voices. Neutral or slight help:
high-pass, mild de-essing, light compression, mud cut. Risky: added breaths (ACE may copy them as noise), micro-timing
changes. Hurts: saturation or exciters (this revises the earlier "can help"), doubling, harmonies, reverb, delay,
presence boost. Reverb, doubling, harmonies, air EQ and the bus chain belong on ACE's output.

## Wordless and cross-language guides

Hum, "mm" and "moo" guides lose the words: ACE takes its syllable plan from the guide. A voice from another language
works only if it sings our phonemes through a cross-language phonemizer. No published naturalness ranking of
DiffSinger voicebanks exists; voice choice stays an A/B test.

## Probe design for P1

Builds `v3b_en_r1f` and `v3b_ru_c1f`; arms baseline, pexp 100, pexp 60, optionally pexp 100 plus vibrato; production
cell (K=2, cs 1.0, capA_dry), 4 seeds per arm per language, `picks.py`.
- Guide gates on CPU, before any ACE take: in-note movement 8-20 cents median with 25-45% of held notes vibrating;
  each note's median pitch within 15 cents of the score on 95% of notes; Whisper/GigaAM error no worse than baseline;
  listening on 3 phrases.
- Take measures: in-note movement toward 13-17 cents and about 40%; kappa no more than 0.05 below the K=2 baseline;
  guide-leak similarity and Awata distance; existing gates; blind A/B "which sounds less synthetic?".
- P3 extra gate on the converted guide: per-note pitch within 10 cents, onset lag at most 10 ms, durations unchanged,
  word error no worse; speaker similarity to ACE's plain voice and to Awata.

## Can Awata's tension, breathiness, energy and voicing be turned on? (checked 2026-12-21)

No. The `use_*_embed: false` lines in `Awata_Weak_DS_v3/dsconfig.yaml` describe the exported network, they are not
switches: `dsmain/acoustic.onnx` has only the inputs `tokens, languages, durations, f0, gender, velocity, spk_embed,
depth, steps` (read with `onnx`, 2026-12-21). Setting a flag to true would make OpenUtau feed an input the graph does
not have. Adding them means retraining the acoustic model on the original dataset, which we do not have.

What the network does take, and we have not varied yet:

- `spk_embed`: seven voice colours (1_original, 2_soft, 3_soft_old, 4_vivid, 5_mature, 6_dark, 7_cute), mixable per
  note via OpenUtau's voice-colour curve. Our guides use the default.
- `gender`: the GEN curve (formant shift).
- `velocity`: consonant speed.
- `depth`: diffusion depth.

Voicebanks that do take tension and voicing: Oktyabrina and Daisuke (installed locally).

### When are those flags turned on? (checked 2026-12-21)

Sources saved in `docs/research/sources/2026-12-21-awata-variance/` (raw HTML git-ignored, text and fetch log kept).

- They are training options, set by whoever trains the voicebank. DiffSinger's configuration schema:
  `use_tension_embed` = "Whether to accept and embed tension values into the model", visibility acoustic; the same for
  breathiness, voicing and energy. The values are extracted from the training recordings and the acoustic network is
  built with an input for each. After export, the yaml line only records what was built.
- MakeDiffSinger's Embeds wiki: the embeds are optional at training time, and enabling too many can make a model
  unstable, so its Colab allows only some combinations. A DiffSinger wiki page on another bank says the same trade:
  no tension/voicing/energy/breathiness for stability.
- OpenUtau shows the BREC, TENC, VOIC and ENE curves only when the voicebank supports them.
- So for Awata Weak v3 the author (HHS_kt) chose them off when training on six mixed third-party datasets. Whether a
  later Awata release has them is unknown: the Awata Weak fandom page answered 403.

### Installed voicebanks trained with the expression inputs (checked 2026-12-21)

| Voicebank | Breathiness | Tension | Voicing | Energy | Variance model | Russian | Commercial use |
|---|---|---|---|---|---|---|---|
| Awata Weak v3 | no | no | no | no | no | yes (hhskt phonemizer) | allowed |
| CHiAKi | yes | yes | no | no | yes | yes (dictionary-ru) | allowed; terms explicitly allow use as a guide vocal and conversion |
| Oktyabrina v1.1 | no | yes | yes | no | yes | native | needs the author's permission (Telegram); "porting into another vocal engine (SVS or voice cloning such as RVC)" prohibited |
| Daisuke v114.1 | no | yes | yes | no | yes | ? | needs permission; same porting ban |

Correction to P4 above: Oktyabrina is **not** cleared for commercial use; she is fine for our private tests, but
not for songfirst's default unless the author grants permission. CHiAKi is the only installed bank with expression
inputs that is commercial-clear.
