# DEMON as a yardstick: does a Russian song keep its words and tune? (2026-12-25)

Kirill: "Yes, install DEMON and test a Russian song. But we don't want to use it. We want to build something better based on our own research."

**DEMON is only measured here.** It lives outside this repository (`~/w/yardsticks/DEMON`, commit a1b3e006). Its code is AGPL: nothing is copied into our code. The small test program that calls it stays there too (`~/w/yardsticks/russian_song.py`).

**Question:** at our settings, do the words and tune of the Russian blues survive in DEMON as well as in our chain?

Song: `bl_new` (101 s, `2026-12-23-blues`). Control: the eight finished takes in `2026-12-24-rewrite`, same guide, lyrics, caption, seeds, same scoring.

| Cell | Settings | Why |
|---|---|---|
| `dm_match` | 5 steps from step 3 of 8 (`steps=5, denoise=0.625`), shift 3, their correction (DCW) off, no timbre example | the same recipe as ours; differences come from the program only |
| `dm_dcw` | same, DCW on (their default) | the correction alone |
| `dm_own` | 8 steps at the same `denoise`, DCW on, timbre taken from the guide | close to how their examples use it |

**Answers fixed before the run** (medians over eight takes; "as well" = words within 0.05 and notes within 0.05 of our control):
1. Both survive in `dm_match`: their speed is a fair target for our own program.
2. Only the tune survives: find what they lose in the words before taking any idea about singing.
3. Neither: their engine is a yardstick for instrumental music only.
4. Could not find out (does not install, does not run, or the control does not repeat).

Also measured: time per take after warm-up, card memory. Not tested here: listening, live change of controls.
