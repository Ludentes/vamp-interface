---
status: live
topic: music-generation
---

# English guides with the DiffSinger pitch model (P1)

Archive: `exp_output/guide_pitch_p1/` (report.md, progress.md, scripts, probes, results; audio git-ignored).
Code: 1a09766 (opt-in `load_rendered_pitch` edits key, `VoiceSettings.load_rendered_pitch`, default off; default
renders byte-identical). Listening: `exp_output/music_symbolic/finals/mp3_guide_pitch/` (three blind A/B pairs).

## Question

Our guides had no natural pitch movement (1.4 cents in-note, no vibrato), and the K=2 covers copied that flat line
("synthetic"). Does turning on Awata's DiffSinger pitch model give ACE a natural pitch line without losing notes?

## Guides

| Guide | In-note cents | Held notes vibrating | Notes within 15 c | ASR recall |
|---|---|---|---|---|
| EN baseline | 1.4 | 0 % | 1.000 | 0.845 |
| EN pexp 100 | 17.0 | 14 % | 0.953 | 0.885 |
| EN pexp 60 | 8.6 | 1 % | 0.988 | 0.892 |
| EN pexp 100 + vibrato | 17.7 | 35 % | 0.971 | 0.878 |

Only pexp 100 + vibrato passes every guide gate. The vibrato (5–6 Hz, 20 c ±20 %, held notes) must be added after
the pitch load, or the load cancels it. Pitch is a fresh random sample per render; each arm is reproduced from its
USTX. Russian arms failed here; the cause was later found to be vowel typing in the voicebank's pitch dictionary,
not empty melisma notes (see `2026-12-21-guide-pitch-ru-vowel-fix.md`).

## ACE takes (K=2, cs 1.0, capA_dry, plain lyrics, seeds 1–4, same seeds as baseline)

| Arm | In-note / vibrato | Kappa | Note hits | Recall | Ring dB | MFCC distance to guide voice |
|---|---|---|---|---|---|---|
| Baseline | 3.9 c / 4 % | 0.849 | 0.972 | 0.952 | 12.5 | 40.7 |
| pexp 100 + vibrato | 13.6 c / 40 % | 0.712 | 0.942 | 0.956 | 10.0 | 29.8 |
| pexp 100 | 13.4 c / 29 % | 0.710 | 0.935 | 0.939 | 10.7 | 29.5 |
| pexp 60 | 7.3 c / 14 % | 0.797 | 0.971 | 0.949 | 11.2 | 34.5 |

- Pitch motion reaches ACE's own natural level (plain ACE takes: 13–17 c, about 40 % vibrato) with pexp 100 + vibrato.
- Kappa drops, but mostly because DTW kappa reads in-note movement as melody error: the pitched guides themselves fall
  from 0.856 to 0.70 with every note on pitch. A note-level check (`probes/take_note_hits.py`, median pitch per score
  note within 50 c) drops only about 3 points.
- The guide-copy check moved toward the guide voice (40.7 → 29.8); voice similarity stayed 0.82. Whether this means
  "more Awata" or "more like any singer" needs the blind listening.
- Ringing improves (12.5 → 10.0 dB). Start-level (provisional) now fails in 3 of 4 pitched takes; not investigated.

## Listening verdict (Kirill, 2026-12-21)

- All three baseline takes sound synthetic.
- `pexp100vib_s1` is good. `pexp100_s4` (no added vibrato) is also good. `pexp60_s3` is better than its baseline but worse than the two pexp 100 takes.
- So more pitch movement sounds better (baseline < pexp 60 < pexp 100), and pexp 100 is what matters; the added vibrato is not needed for the listener. Default stays pexp 100 + vibrato
  (the only arm passing every guide gate); plain pexp 100 is an accepted alternative.
- Adopted: English guides use pexp 100 + vibrato (`load_rendered_pitch`, pexp 100, vibrato added after the load).
  The guide-copy shift toward the guide voice did not read as "more Awata" to the listener.
- Consequence: DTW kappa cannot gate humanised guides; the note-level melody gate is now needed.

## Open

- Melody gate for humanised guides: keep DTW kappa, or add a note-level gate (needs a harness change, also in songfirst).
- Start-level failures on pitched takes.
