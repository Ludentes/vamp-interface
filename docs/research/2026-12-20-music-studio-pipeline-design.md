---
status: superseded
superseded_by: 2026-12-20-music-studio-pipeline-design-v2
topic: music-generation
---

# Studio-style song pipeline: design from four architecture reviews

Kirill's objection to the pipeline we ran on 2026-12-20: it plays scatter-gather. ACE-Step renders a finished mix, MelBand
RoFormer pulls the vocal back out, RVC re-voices it, and we mix again. Every hop adds its own damage (bleed, clicks,
+5 dB at 2–6 kHz), and each later stage repairs the previous one. His proposal: copy what professionals do. The singer
records a separate track that is *conditioned*: on the backing, a guide melody, the lyrics and the click. Pick the best
model per stage and parameterize each stage (voice, timbre, base note, …).

This doc folds in four reviews made the same day, each reading both code and papers. Reports and source archives:

- `sources/2026-12-20-music-pipeline-arch/report-ace-step.md`: ACE-Step 1.5 in ComfyUI against upstream and the tech
  report (arXiv 2602.00744) and the v1 paper (2506.00045).
- `sources/2026-12-20-music-pipeline-arch/report-rvc.md`: RVC as vendored in TTS-Audio-Suite against upstream RVC
  and the VITS, HiFi-GAN, NSF, ContentVec, RMVPE, FCPE and Seed-VC papers.
- `sources/2026-12-20-music-pipeline-arch/report-separation.md`: Mel-RoFormer (kijai node, python-audio-separator)
  against the Mel-RoFormer and BS-RoFormer papers and the model cards.
- `sources/2026-12-20-conditioned-vocal/report.md`: what exists for conditioned vocal recording, score-driven
  singing, backing generation and glue, with per-stage parameter tables.

Claims below are as the reports state them; the four RVC bugs I checked against the code myself.

## What the reviews changed

**The current pipeline has silent bugs, so its artifacts are not all inherent.** TTS-Audio-Suite's RVC breaks the
contract between training and inference in four places:

- **Pitch bins:** the coarse pitch is binned on a 50–1600 Hz scale at inference and 50–1100 Hz in training. That
  puts it 2.5–5.4 semitones off (`vc_infer_pipeline.py:176`).
- **Content layer:** features come from ContentVec layer 11, not 12 (`loaders.py:205`).
- **Index retrieval:** it takes k=1 nearest neighbour instead of upstream's k=8 weighted average (`vc_infer_pipeline.py:104`).
- **Output level:** output is always peak-normalised to 0.99, upstream does it only on overflow (`:292-293`), which
  explains our −0.09 dBFS peaks.

On top of that, RMVPE's voicing threshold is 0.03 where its paper uses 0.5, and three hard voiced/unvoiced switches
fire together. That is the most likely click mechanism. The pack also has ten fail-open paths that return the input
or `None`.

ACE-Step's lyric skipping is mostly structural:

- The 5 Hz planner must emit exactly `duration*5` codes, and our lyrics need about 130 s at 66 bpm against 120 s.
- ComfyUI's planner CFG uses the "legacy" negative (same caption and lyrics), so it never strengthens the lyrics.
  Upstream fixed this (`NO USER INPUT` negative, assistant turn left open).
- Clipping comes from an unbounded VAE output (no tanh, and the std-based normalisation never fires on music).

The separation chain was partly mis-built:

- Gabox denoise-debleed is an instrumental-target model, so it was dropped.
- kijai's node runs in fp32 with overlap fixed at 2.
- anvuew's "less aggressive" de-reverb checkpoint also strips separation residue and off-centre harmonies, because
  of an alignment bug in its training.

**ACE-Step has the right idea inside it, but not usably yet.** Its "lego" task generates one named track (for example
`vocals`) over a source audio. Repaint regenerates a section. The timbre encoder takes a reference voice as one
2048-d token. Stock ComfyUI reaches none of these:

- `forward()` hard-codes the chunk mask and source.
- The timbre reference is coupled to cover mode.

Lego runs on the base models only, and the checkpoint the code expects for it (`is_lego_sft`) is not released.
Users on the issue tracker report about 1 usable take in 10 on dense mixes and 1 in 4 on sparse ones, with no
rhythmic lock. It is worth an hour as a lottery, not as a stage.

**No open model reliably sings a dry vocal over a backing we supply.** The controllable open route is symbolic: a
score drives a singing synthesizer, the way a guide vocal is made in a studio.

## The design

The spine is one **song spec**, a MIDI or MusicXML file plus a small sidecar. Every stage reads it and is checked
against it. It holds:

- tempo map (rubato included), key, meter, form;
- a chord track;
- the vocal melody with a lyric syllable on each note;
- dynamics and pedal.

| Studio step | Stage | Top choice | Fallback |
|---|---|---|---|
| Chart / arrangement | Song spec | Drafted with `YuE2GenerateABC` (native ComfyUI node, melody + chords as ABC), edited, converted to MIDI; or hand-written in MuseScore | An ACE-Step demo transcribed: melody by GAME (openvpi, MIT), chords/beats/key by SheetSage2. Separation then serves transcription only and never reaches the final audio |
| Backing recorded first | Piano stem | MIDI rendered by sfizz (BSD-2) with Salamander Grand V3 (CC-BY 3.0): dry, exact, no learned artifacts | ACE-Step 1.5 instrumental pass (fixed tempo only; key/bpm/meter explicit, instruments prompt-only) |
| Guide vocal | Dry vocal from the score | OpenUtau + DiffSinger voice CHiAKi. It has Russian and English, allows commercial use and explicitly allows RVC conversion of its output. Every expressive control is explicit | English only: SoulX-Singer score mode (Apache-2.0, ComfyUI node). Lottery: ACE-Step lego `vocals` |
| Session singer | Voice swap on a *clean dry* input | RVC with the four fixes, transposed as the spec says | SoulX-Singer-SVC zero-shot (Apache-2.0). Seed-VC is archived and GPL |
| Mix engineer | Mix and master | Our existing chain (`postprocess.py`) minus separation and repair | — |

Why this removes the hops:

- The vocal is dry by construction, so there is no separation, de-reverb or debleed.
- The vocal and piano share one tempo map, so timing locks even with rubato. Neither ACE-Step nor YuE2 treats tempo as
  a hard constraint.
- The melody, key and chords that condition the singer are exact rather than transcribed.
- RVC sees the input it was designed for: a clean, dry, monophonic vocal.

## Parameterization

The full per-model tables are in the conditioned-vocal report. This summary uses E for an explicit control, P for
prompt-only and N for not available.

| Spec field | Piano (MIDI + sfizz) | ACE-Step 1.5 | DiffSinger/OpenUtau (CHiAKi) | RVC |
|---|---|---|---|---|
| Key, tempo map, meter | E (full map) | E (single bpm, key, meter) | E (from MIDI) | — |
| Chords, melody | E | N (lego/cover only) | E notes | — |
| Voice identity / timbre | — | E-ish: one reference token, coupled to cover in ComfyUI | voicebank + `CLR` sub-banks | E model `.pth` + index |
| Base note / transposition | E | P | E `SHFT` ±36 st, per-note | E `pitch` semitones |
| Gender / age | — | P | E `GEN` −100…100 | via model choice |
| Vibrato | — | P | E per note: depth, period, in/out, drift | from the input f0 |
| Breathiness, tension | — | P | E `BREC`, `TENC` | — |
| Energy / dynamics | E velocity, CC64 | P | E `DYN`, `VOIC`, `VOL` | `volume_envelope` |
| Phoneme timing | — | N | predicted, editable per phoneme | follows the input |
| Language | — | E (`ru` included) | E phonemizer (DIFFS RU / EN) | language-agnostic |

Per-stage checks against the spec take the place of sampling-time losses:

- the vocal's pitch stays in key and in range (from its f0);
- every lyric is sung (Whisper or forced alignment on the dry vocal);
- vocal and piano onsets agree with the tempo map;
- the master meets loudness and peak targets (−14 LUFS, −1 dBTP).

On the ACE-Step fallback path, upstream's attention-alignment score (lyric coverage from the DiT's cross-attention,
no decode) is a free best-of-N ranker.

## Plan, cheapest decisive step first

1. **Patched RVC arm in the running A/B round.** Apply the four fixes, a fixed seed, RMVPE threshold 0.3 and a
   5-frame f0 median, on the cleaned vocals. Also check the fcpe arm for a silent RMVPE fallback and drop the crepe
   arm, which has no voicing detection. This tells us how much of the harshness was our bug, and it is needed on
   every path, because RVC stays the "session singer".
2. **Symbolic spike, one Russian verse (16–24 bars, about half a day).**
   - Hand-written MIDI: melody, chords, left-hand arpeggios, about 60 bpm with one ritardando.
   - Piano through sfizz + Salamander.
   - Vocal from OpenUtau + CHiAKi. OpenUtau has no headless render, so this is a GUI export.
   - Patched RVC on the vocal, then the existing mix chain.
   - Score it with `ab_eval.py` against the current chain (clicks, 2–6 kHz, true peak) and Whisper WER for
     intelligibility.
3. **One-hour lottery: ACE-Step lego `vocals`** over our ACE instrumental, run with upstream ACE-Step-1.5 on the
   shard (base model, `thinking=False`, timbre reference). It promotes only if it beats step 2 on the same metrics.
4. **Fallback-path fixes, independent of the decision:**
   - −1 dBTP limit after VAE decode;
   - lyrics that fit the duration;
   - a ported planner-CFG fix;
   - fp16 and overlap exposed in the separation node.

## Risks and open questions

- **Russian stress:** DiffSinger's G2P picks the stress, so lyrics may need manual stress marks or phoneme overrides.
- **Musical quality:** the musical result depends on how good the MIDI is. A flat MIDI renders a flat performance.
  YuE2's ABC planner (weights CC BY-NC 4.0, individual creators may monetise) or a human arrangement carries that
  weight.
- **Licences:**
  - Unclear: Sayano (RVC voice), unwa and Gabox weights.
  - Share-alike or copyleft: anvuew de-reverb is GPL-3.0.
  - CHiAKi's terms forbid extracting its weights, so we stay inside OpenUtau.
- **Who owns the song spec:** Kirill by hand, an LLM drafting ABC, or YuE2. This is the open product question.
