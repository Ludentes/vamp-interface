---
status: live
topic: music-generation
---

# The table of all recordings

Every recording we make is one row: how it was made, how it scored, what a listener said. Kirill, 2026-12-25: "Our general one test approach is wrong. [...] This way we can compare faster and better."

File: `exp_output/music_catalog/recordings.parquet`. It stays out of git and is rebuilt in a few seconds from the small files beside each recording.

## Use

```bash
.venv/bin/python -m scripts.music_catalog build
.venv/bin/python -m scripts.music_catalog compare "FIRST" "SECOND"
```

FIRST and SECOND are conditions on the columns, for example `run = 'pipeline_runs/2026-12-24-rewrite' and cell = 'bl_new'` or `program like 'DEMON%'`. In Python: `polars.read_parquet(...)`.

## How it grows

- **Down:** a run that leaves `takes/*.json` and bench results is found by itself. Rows stay when their files are deleted.
- **Across:** a new number in the bench becomes a column by itself; older recordings are empty there until scored again.
- **Listening:** add a line to `exp_output/music_catalog/ear.csv` (this file is in git). A line for a recording that does not exist stops the build.

## How it compares

- Pairs have the same song (same words and score), style and seed. `--any-genre` lets the styles differ.
- **Each song counts once**, however many seeds or styles it has. "Chance" is how often so lopsided a result comes up if nothing differs (Wilcoxon signed ranks, so one odd song cannot decide it). With fewer than six songs it cannot go below 0.05, whatever the seeds say.
- Many measures at once: about one in twenty looks special by luck.
- Sound measures (`timbre.*`) are compared only within one bench version: 1.5 moved them.
- The buzz number (`timbre.hf_hnr_db`) has not followed the ear so far.

## Rule for new tests

Five to ten songs in several styles, several seeds each. One song gives a hint, not a verdict.

## Limits

`genre` is the name of the style description we sent, so early runs say `capA_dry`. 112 old covers (`final_v3`) have no song id, because no score was given to the bench; they cannot be paired.
