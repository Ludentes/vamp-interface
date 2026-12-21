---
status: live
topic: music-generation
---

# Russian main song on the G4 guide with the noised start

Spike archive: `exp_output/ace_ru_g4/` (report, progress, scripts, probes, picks). Question from
`2026-12-21-ace-en-cover-noised-start.md`: can one G4 guide serve the main song in both languages?

## Result

Yes, with a cost. Full song, K=2, cs 1.0, capA_dry, acute lyrics, 8 seeds; E4 numbers are the RU spike's takes, not
regenerated.

| | G4, K=2 | E4, K=2 | G4, K=0 (final_v3) |
|---|---|---|---|
| kappa median | 0.81 | 0.775 | 0.32 |
| recall (GigaAM) | 0.80 | 0.83 | 0.48 |
| lines with kappa >= 0.5 | 0.92 | 0.79 | 0.52 |
| takes with a skipped line | 3 of 8 | 1 of 8 | 4 of 4 |
| ringing median dB | 10.95 | 12.2 | 10.3 |
| buzz fails (provisional) | 7 of 8 | 0 of 8 | 0 of 4 |
| takes passing every validated gate, nothing skipped | 3 | 2 | 0 |

- Notes 60-65 are now hit 0.78-0.92 of the time on G4 (0.25-0.36 at K=0); the weak note moves to the top C5 (0.55).
- The cost: 3 of 8 seeds lose words in the opening lines (sung on tune, words not recognised), and buzz fails in 7
  of 8, as EN does on G4. So buzz follows the guide height, not the language. Seed ranking removes the opening losses.
- Line-final «т» kept in every take on both guides; inner-word losses slightly more frequent on G4.
- Vocal timbre distance to the guide voice: 48 on G4, 40 on E4. The G4 takes are less like the synthetic guide
  voice, which matters for `2026-12-21-synthetic-voice-in-covers.md`.

## Decision pending listening

"One guide height" means main song G4 and alt song E4, in both languages (EN alt on G4 was worse). Adopt G4 for RU
main only if the buzz is inaudible. MP3s: `exp_output/music_symbolic/finals/mp3_ru_g4/` (`umka_v3_ru_cover_g4_1_s2`,
`_2_s5`, `_3_s8`). Open: the start level is low on G4 in both languages; a G4 guide with a 1-bar piano intro is
untried; use 12 seeds if 5 usable takes of 8 is too few.
