# Listening protocol: per-dimension song ratings

Purpose: every future listening round also validates the measurement harness (`scripts/music_eval/`). Each
question below matches one harness dimension, so a rating can be set against the metric for that dimension.

## Setup

1. Headphones, the same pair every round. Set the volume once on the first song and leave it.
2. Songs are blind: files are named `L01`, `L02`, …; the key stays in `_keys/` (git-ignored).
3. Listen to each song once, top to bottom, without skipping. Then fill its row. A second listen is allowed only
   for the *where* columns (times).
4. Rate each dimension on its own. A song can be beautiful and still too echoey; score them separately.

## The sheet (`ratings.csv`, one row per song)

Scores are 1–5, where 5 is best (no problem) and 1 is worst (the problem spoils the song). Leave a cell empty if
you cannot judge.

| Column | Question | 5 means | 1 means |
|---|---|---|---|
| `words` | How many sung words did you understand without reading the lyrics? | nearly all | almost none |
| `lines_ok` (y/n) + `lines_note` | Was any line skipped, repeated or mumbled? Note which, roughly where (m:ss) | – | – |
| `melody` | (Only for cover takes, after hearing the guide once) Does it sing *our* tune? | same tune | different tune |
| `opening` | Do the first 30–40 s hold your attention (does the song get going)? | starts strong | nothing happens for too long |
| `pauses` | Are there pauses or silences that feel too long, inside or at the end? Note where (m:ss) | none | long dead stretches |
| `pitch_height` | Is the voice comfortable in height? | comfortable | strained / too high (or too low: write "low") |
| `echo` | How much echo / reverb on the voice? If it changes, rate the worst part and write "late" or "early" | dry and close | washed out |
| `metallic` | Does the voice sound metallic, buzzy, robotic? | natural | very metallic |
| `clicks` | Clicks, crackles, glitches? Note times | none | many |
| `overall` | Overall, how much do you like it? | love it | dislike |
| `notes` | Anything else, free text | | |

## What the answers feed

| Column | Harness metric (see `report.md`) |
|---|---|
| `words` | `intelligibility.word_recall` |
| `lines_ok` | `completeness.skipped_lines`, `repeated_lines`, `garbled_lines` |
| `melody` | `melody.dtw_kappa` (gate), `pitch_acc_50c_transp`, `onset_f1_100ms` |
| `opening` | `start.first_vocal_s`, `start.start_mix_rel_db_40`, `start.start_onset_ratio_30` |
| `pauses` | `structure.longest_vocal_gap_s`, `longest_dead_air_s` (internal), `trailing_silence_s` |
| `pitch_height` | `register.f0_p90_midi`; also the vocal's spectral centroid (`probes/perceived_height.py`): "too high" so far tracks brightness, not f0 |
| `echo` | `room.decay_ms`, `room.decay_ms_early`, `room.decay_ms_late` |
| `metallic` | `timbre.peak_ringing_db`, `timbre.hf_hnr_db` |
| `clicks` | `artifacts.clicks` |
| `overall` | `aesthetics.songeval.mean`, `aesthetics.audiobox.CE/PQ` |

After a round: run the harness on the same files (`--batch`), then
`exp_output/music_eval/probes/analyse_validation.py` gains one Spearman row per column. With 8 songs a correlation
is a pilot (95 % CI roughly ±0.6); pool rounds before moving a gate.

## Pack design for the next round

- Mix in two **anchors** every round: the ACE EN reference (known good except pauses) and one deliberately bad
  file from `exp_output/music_eval/audio/deg/` (e.g. `A_reverb_high` or `A_comb_0.8`). They check that the scale
  is used the same way each time.
- Aim for 10–12 songs, spanning the spike conditions (cover strength, pause fixes, voice/key/mix).
