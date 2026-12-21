---
status: live
topic: music-generation
---

# ACE cover keeps our melody in Russian: start from the noised guide

Spike archive: `exp_output/ace_ru_cover/` (full report `report.md`, log `progress.md`, reproduce commands, every
script and probe listed with its purpose). Follows `2026-12-21-final-songs-v3-results.md`, where Russian covers
lost our tune (kappa 0.14–0.32) while English covers kept it.

## Result

Starting ACE's sampler from the noised guide latent at step 2 of 8 (start sigma 0.90; upstream ACE's
`cover_noise_strength` ≈ 0.1; `run_cover.py --noise-start 2`, KSamplerAdvanced, no node change) makes the Russian
covers follow our melody on both full songs, 8 seeds each, E4 guide, cs 1.0, capA_dry, acute lyrics:

| song | kappa before → K=2 | RU recall before → K=2 | skipped lines |
|---|---|---|---|
| main | 0.22 → 0.775 (0.74–0.86) | 0.76 → 0.83 | none in 7 of 8 takes |
| alternative | 0.42 → 0.796 (0.71–0.85) | 0.72 → 0.76 | bridge (lines 17–20) without words in most seeds; 2 of 16 takes complete |

- With a piano-accompaniment guide (`render_guides.py --acc build`): main kappa 0.835, first vocal 3.9 s, ringing
  10.9 dB.
- K=1 is too weak (0.59); K=3 follows closer (0.83) but its median ringing (12.6 dB) is over the gate.
- One main-song take (K=3, seed 2) passes every quality gate: the first take in the project to do so.

## Cause: register, not language

On the same E4 guide, ACE's English voice sings A3–C4 at pitch; its Russian voice lifts every note below about E4
(A3 sung as A4, C4 as F#4; hit rate 0.06–0.15). Choruses (high) were followed, verses and bridge (low) were not.
At K=2 the low notes are hit 0.63–0.86. An 8-line excerpt does not reproduce the failure (RU and EN score the
same there), so Russian covers must be screened on full songs.

## Rejected

- The measurement: RU guides score kappa 0.74/0.76 on their own score; GigaAM understands them.
- A word-free guide (sine, flute, "la"): ACE loses the words; it takes its syllable plan from the guide codes.
- The EN guide audio with RU lyrics: worse (0.36 vs 0.455).
- Lyric form (plain, acute, lengthen), a Russian-singing timbre reference, the low-voice caption, the ACE language
  tag "en": no effect beyond seed noise. G4 guides lose lines.

## Listener evidence

- First listener liked `umka_v3b_ru_cover`: it keeps much more of our tune than its kappa (0.47 breath-free,
  12 of 24 lines ≥ 0.5, onset F1 equal to the English cover). Of its 7 "skipped" lines, 4 (the bridge) are real and
  3 are GigaAM misses of the hook «Умка, я здесь».
- Second listener heard swallowed word endings in the alternative-song covers: the final «т» of line-final verbs
  (молчит, прилетит, заговорит heard as молчи, прилети, заговори). The plain take loses the same endings, so the
  cause is ACE's diction of a final stop after a held vowel, not the cover method or our rhythm (line-final notes
  are 1.5–2 quarters with an eighth rest). About half the K=2 seeds keep the «т»; `probes/endings.py` checks it.

## Copy check

Take-to-guide similarity rises with K (mix 0.78 → 0.85 at K=2; a copy is 1.0) and the vocal timbre does not move
toward the synthetic voice, but accompaniment similarity rises 0.80 → 0.86: the guide's synthetic arpeggio may
leak into ACE's piano. The piano-guide variant avoids the question. Listening must confirm.

## Recommended settings for Russian covers

`run_cover.py --noise-start 2 --strength 1.0 --caption capA_dry --lyric-mode acute` on the E4 guide (steady or
piano accompaniment); 8 seeds per song ranked by `scripts/picks.py` (no skipped line, then validated gates, kappa,
provisional gates); for the alternative song also prefer seeds that keep the line-final «т».

## Open

- Listen to the picks (MP3s in `exp_output/music_symbolic/finals/mp3_ru_fix/`) for leakage, bridge words and «т».
- English with the noised start (E4 guide, K=2, 4–8 seeds, both songs).
- Alternative bridge words: the 2-bar hook draft `v3b_en_c3`, "lengthen" on the bridge only, K=2 with cs below 1.0.
- Line-final «-ит» verbs: seed selection now; a lyric rewrite of those line ends later.
- Upstream `cover-nofsq` (raw latent as the cover source) exists but was not tried.
