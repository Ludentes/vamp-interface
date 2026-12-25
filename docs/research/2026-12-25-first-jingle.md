---
status: live
topic: music-generation
---

# The first jingle, by hand (2026-12-25)

Question: do our song tools hold words, tune and name in 15 seconds? Kirill agreed to one jingle by hand before we automate. **Kirill has not listened yet.**

> Раз — картины, два — витрины, три — сияет весь музей!
> Кто командует парадом? — Умка! Умка!

**Form:** 144 bpm, 4/4, light swing, E major. One bar of intro and eight sung bars are exactly 15.0 s. The count climbs a step each time; the question slips against the beat; the name is a falling third, first high, then on the home note.
**Settings:** the recipe's (CHiAKi plain, carved band without bass, K=3, jitter off, `jazz_swing`, seeds 1-8), bench 1.5.

## Three rounds of words, eight takes each

| Version | Change | Words heard, mean (best take) | Takes with both names (GigaAM) | Takes with no failed gate |
|---|---|---|---|---|
| v1 | «раз — экраны … весь музей» on eighths | 0.56 (0.69) | 2 of 8 | 7 of 8 |
| v2 | «раз — картины»; «весь музей» and "Umka" on longer notes | 0.62 (0.85) | 2 of 8 | 6 of 8 |
| v3 | «наш музей» | 0.48 (0.85) | 2 of 8 | 1 of 8 |

v2 was kept for its best takes; with eight takes the difference in the means to v1 is not proven. Full songs reach about 0.9.

- «раз экраны» was heard as «разыграны» in both recognisers: the known rule about words that join. «Раз картины» is heard in 7 of 8.
- «музей» was not written correctly by GigaAM in any of the 24 takes, and only once by Whisper («узей», «уже», «сюжет»). It is weak in the guide too (v1: «мужей»). Not solved.
- v3 is worse almost everywhere, also in places whose words did not change. One word may not be the cause: every render of the guide has its own random noise. Not separated.
- Longer notes on the name did not raise the count of takes with both names. The recogniser is a poor judge of this name; the ear decides.

## What a jingle needs that a song does not

- **Length by arithmetic:** choose the tempo so that the bars fill the time (9 bars at 144 = 15 s).
- **A cut:** the guide adds about 5 s after the voice. Some takes begin with 1.5 s of silence and play on after the voice, others play the intro and stop on time. So each take gets its own 15 s window (`scripts/finish.py`).
- **Some composer rules do not fit:** repeated lines, a full cadence by step, and phrase speed are rules for songs. A two-line form for jingles is missing in the composer.
- **Seeds matter more:** one lost word is a large part of 13 words. About 2 of 8 takes are usable by the numbers.
- **Not made yet:** other ideas for the same brief, 30 s, a version without singing, a 2-3 s logo of the name alone.

## Files

Run folder: `exp_output/pipeline_runs/2026-12-25-jingle/` (`build_song.py`, `check.sh`, `build_voice.sh`, `covers.sh`, `heard.py`, `finish.py`). Listening files, not in git: `exp_output/fundamentals_acceptance/listen_2026-12-25_jingle/`. A = v2 seed 2 (window from 1.55 s), B = v2 seed 8 (0.55 s), C = v2 seed 5 (0.35 s). All at -18.9 LUFS, set by the take with the least headroom; a final needs its own loudness step.
Rights: guide voice CHiAKi, credit "Guide Vocal: CHiAKi (DiffSinger)".
