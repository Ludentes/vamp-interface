# Is it the rounding? (2026-12-25)

Kirill: "What is the difference between demon and us that account for 8% of right notes?"

Written before the run. Already known: both programs start at the same noise (0.8333) and take the same five steps, so
"DEMON starts closer to the guide" is wrong. They round the guide's codes differently (`docs/research/2026-12-24-comfyui-code-rounding.md`).

- **ours_clip:** our chain, only the rounding changed to the authors'. If rounding is the cause, notes and buzz move to DEMON's.
- **dm_tanh:** DEMON, only the rounding changed to ComfyUI's. If rounding is the cause, notes and buzz move to ours.
- **Control:** our chain with nothing changed, in the same tool, must give the stored takes again.
- Neither moves: rounding is not the cause, and something else must be looked for.

## Result: yes, the rounding

80 takes in each cell (`results/compare.md`; median over seeds, then over six songs):

| | Ours, ComfyUI rounding | Ours, authors' | DEMON, ComfyUI rounding | DEMON, authors' |
|---|---|---|---|---|
| Notes right | 0.857 | 0.925 | 0.839 | 0.938 |
| Words | 0.893 | 0.905 | 0.875 | 0.881 |
| Buzz number, dB (higher = more) | 11.7 | 15.1 | 12.8 | 15.7 |

- The authors' rounding gives about 7 points more right notes in both programs, up in 6 of 6 songs (chance 0.031, the smallest possible with six songs).
- With the same rounding the programs differ by 0.005 or 0.007 in notes. DEMON keeps 0.8 to 0.9 dB more buzz in all six songs; reason not looked for.
- Buzz rises about 3 dB with the authors' rounding in both programs. Not listened to; this number has not followed the ear before.
- Words: no clear change.
- **Control:** our 80 unchanged takes are the stored ones, sample for sample.
- **Against it:** the Russian blues of 2026-12-24 lost notes with the authors' rounding (0.873 to 0.797), and on a Russian blues DEMON was lower too (0.794 against 0.857). The two jazz songs of that day gained a little. So the blues is the one song that loses. Why is not known.

SongEval and AudioBox were not run here. The recipe stays until Kirill has listened.

## A trap found on the way

The first set of our takes was thrown out and deleted: `scripts/number_guide/cover_lab.py` lets ffmpeg turn a mono
guide into stereo, which makes it quieter than in ComfyUI. The control showed it. These takes come from the real ComfyUI with a
small test node (`scripts/nodes/authors_rounding/`).
