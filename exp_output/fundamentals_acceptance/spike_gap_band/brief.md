# Spike brief: band only in the gaps (2026-12-23)

Trigger: Kirill on `listen_jazz_groove/A_voice_guide.mp3`: "19th second full loss of audio is very strange. Generally
mediocre but this is more about how words sound and general rythm for this."
Measured (`diagnosis_recall/dropouts.py`): A (V1 seed 5) has four near-silences, 42-45 dB under its median, at 19.35,
36.05, 37.95 and 44.25 s. The voice-only guide has a true silence or near-silence at each of those places. In V1, 2 of 8
seeds have dropouts.

Question: does a guide with the voice alone while she sings, and the full band (bass included) only between phrases,
remove the dropouts and carry some groove, while keeping voice-only word recall?

Jazz draft with the line 5 stress fix; new builds. K=3, cs 1.0, acute, `jazz_swing`, seeds 1-8, all on the shard,
harness v1.4. Awata pexp60fixvib, transpose +5 as before.
- V: voice only (`--acc none`), the reference.
- G: band gated to the gaps. Band gain 0 where the voice sounds (20 ms frames above -40 dB of its 99th-percentile
  frame, widened by 60 ms each side), 1 elsewhere, 40 ms smoothing.
- D: carved band without bass (D2's recipe), the groove reference.

Pre-registered answers: (a) G has dropouts in 0 of 8 takes, paired recall against V >= -0.03 median, and mix swing
>= 1.25: G becomes the band-style recipe; (b) dropouts gone and words kept, swing not raised: G still replaces
voice-only; (c) words lost; (d) dropouts remain; (e) could not find out.
