---
status: live
topic: music-generation
---

# Post-processing the pipeline's songs: approach and first measurement

> **Correction (2026-12-20, later the same day).** The click counts in this doc come from `analyze_audio.clicks`, which
> also fires on any onset after near-silence. A gated count (`scripts/music_pipeline_shard/gated_clicks.py`) excludes
> those: the separated vocals have 2–6 real in-signal events rather than 15–21, and RVC outputs have 9–22 rather than
> 31–66. RVC still adds real clicks, but "RVC triples the clicks" overstates it. See `2026-12-20-rvc-ab-round-1.md`.
> The four silent RVC bugs found afterwards (`2026-12-20-music-studio-pipeline-design-v2.md`) also apply to every RVC
> run described here.

Kirill listened to the 2026-12-20 shard renders (`2026-12-20-music-pipeline-shard-run.md`). The artifacts that bother
him are **crackles/clicks** and a **metallic/harsh voice**. Research report, with citations and 40 saved source cards:
`sources/2026-12-20-music-postprocessing/report.md`. One claim checked against our installed RVC code: `protect` blends
`feats*protect + feats0*(1-protect)` on unvoiced frames and only below 0.5
(`TTS-Audio-Suite/engines/rvc/impl/vc_infer_pipeline.py:147-152`), so **lower protect = more protection**. Applio's
docs say the opposite.

## Where the artifacts come from (measured, `scripts/music_pipeline_shard/analyze_audio.py`)

| Stage | Finding |
|---|---|
| ACE-Step song | EN clips: 45 samples at 0 dBFS (true peak +0.06 dBTP). A few clicks are already in the generated audio. |
| Mel-Band separation | Clean levels; 15–21 click-like transients in the vocal stem (some may be piano bleed). |
| **RVC** | **The main culprit.** Clicks rise to 40–57; +5 dB in 2–6 kHz (harsh/metallic); peaks −0.09 dBFS; mono. None at the 30 s chunk boundaries. |
| Final mix | −18 LUFS (quiet), narrower stereo. |

## Experiment: repair after RVC (`postprocess.py`, tag v1)

The chain: ffmpeg adeclick(threshold 4) → high-pass 90 Hz → adynamicequalizer cut-above at 3.5 kHz (adaptive, ratio 3)
→ deesser. Then pedalboard compressor 2.5:1, vocal level matched to the original separated vocal, dry centred plus a
stereo reverb send (18 %), sum with instruments, light bus compression, limiter, and two-pass loudnorm to −14 LUFS / −1 dBTP.

| | EN before → after | RU before → after |
|---|---|---|
| Final loudness | −18.0 → **−14.0 LUFS** | −18.0 → **−13.8 LUFS** |
| Final true peak | −3.3 → −5.3 dBTP | −2.1 → −1.0 dBTP |
| Vocal 2–6 kHz (rel.) | −12.8 → −14.1 dB | −13.7 → −14.9 dB |
| Vocal click events | 40 → 39 | 57 → 89 |

**Verdict:** mastering and loudness are solved, and harshness is trimmed by ~1.3 dB of the ~5 dB that RVC added.
**Crackle is not fixed by post-hoc DSP.** ffmpeg's adeclick models isolated impulses, not RVC's crackle, and compression
raises the remaining crackle relative to its surroundings (the click counter is relative and crude, so treat the RU
increase as a flag, not a number). This matches the research: a damaged stem cannot be mastered clean.

## Recommended approach, ranked by expected value

1. **Fix the RVC input.** De-reverb (anvuew Mel de-reverb, "less aggressive" first) and denoise/debleed the vocal stem
   *before* RVC. ACE's vocal carries reverb and piano bleed, both listed causes of robotic or crackly RVC output.
   Tooling: python-audio-separator (★1.6k, active) or ZFTurbo MSST. This splits the ComfyUI graph:
   separation → script → RVC.
2. **Gentler RVC settings.** Index 0.75 → **0.3–0.5** (an unknown community voice's index carries its dataset noise),
   protect 0.33, rms_mix 0–0.25. A/B the f0 method: rmvpe ("a little harsh") vs fcpe vs mangio-crepe hop 128.
3. **Better separation.** Kim FT2 *bleedless* (same architecture, drops into kijai's node) or BS-RoFormer Leap Xe
   (+0.7 dB SDR, Python only).
4. **Seed choice and −1 dB before saving** for the ACE song (cheap; avoids its clipping).
5. **Then** the `postprocess.py` chain for the de-harsh, stereo reverb and master. It already works for loudness.
6. Experimental only, judged blind: Apollo, AudioSR, SonicMaster (generative, can hallucinate; pickle checkpoints).
7. A commercial reference, if quality matters more than automation: iZotope RX (de-crackle, spectral repair) + Ozone.

Every step is gated on the same metrics before and after (clicks, 2–6 kHz energy, true peak, LUFS), then a blind listen.
