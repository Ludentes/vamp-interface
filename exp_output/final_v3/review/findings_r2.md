# Review round 2 (independent subagent, 2026-12-20): render_guides.py, build_guide.sh, score_takes.py, score_loop.sh, tables.py

Read-only review; no script under `scripts/` was edited. Probes are in `probes_r2/` (run commands are in each
probe's docstring or header). p3 wrote scratch guides to `probes_r2/out/`, not to `guides/`. No GPU work, no
ComfyUI, no harness run.

## Findings

| # | Sev | File:line | Finding |
|---|---|---|---|
| 1 | Medium | render_guides.py:158,162,186,193 | Breath ("AP") notes from `vocal_plain.mid` count as notes. In the v3 songs the first breath (7.75 q) sits in the bar before the first sung note (8.25 q), so `shift_bars` comes out as 0, not 1. Every v3 guide therefore has a **2-bar intro** (first sung note at 7.5 s), while every v3b guide has the intended 1-bar intro (4.1 s). This confounds any v3 vs v3b comparison of start or first-vocal metrics. The same notes go into the score MIDI: 17 of 201 notes in v3 and 24 of 194 in v3b are pitched breath notes, which the harness melody metrics (voicing recall, onset F1, kappa) score as notes that should be sung. `first_note_s`, `vocal_range` and `vocal_median` in the JSON also count the breaths. Inherited from render_guides_v2. |
| 2 | Medium | tables.py:143-144 (with score_takes.py:23 / score_loop.sh:56) | The per-song ranking puts cover takes and plain takes in one list, but the two are not gated on the same checks. Plain takes are scored without a score MIDI, so they never get the `melody_shape` gate; all 105 cover takes do (p5). So "quality pass first" favours plain takes on structural grounds. Today 0 of 105 cover takes pass quality and 1 of 83 plain takes does. |
| 3 | Medium | score_loop.sh:44 | A take whose harness run raised has `<label>.error.txt` and no `<label>.json`. It therefore stays in `pending.txt` forever, and the harness is re-run on it every 60 s with no back-off and no cap (p4). Fix: count `.error.txt` as done, or keep a retry counter. |
| 4 | Medium | score_loop.sh:60 / score_takes.py:37 (evaluate.py batch) | Every batch rewrites `results/harness/results.csv` with only that batch's rows. The real tree has 188 JSONs but 24 CSV rows (p4). tables.py reads the JSONs, so it is unaffected; its docstring (line 1), score_takes' docstring and anyone reading `results.csv` are not. Fix: point tables' docstring at the JSONs, and give each batch its own `--out-dir` CSV or rebuild the CSV from the JSONs. |
| 5 | Low | tables.py:111-114,133 | Takes with no harness JSON (error, or not scored yet; 80 right now) drop out of the tables without notice. A cell's `n` then counts only the scored takes, so a half-scored cell looks complete. Fix: add an `n_takes` column, or `scored/total`. |
| 6 | Low | tables.py:144 | A missing `dit` (AAS off or its JSON missing) is ranked as 0. Measured `dit_score` runs from 0.029 to 0.157, so 0 is effectively last; that is fine, but it is implicit. `-(x or 0)` also treats a real 0.0 the same as None. Fix: use `-1` or `math.inf` as an explicit sentinel. |
| 7 | Low | tables.py:68-70 docstring | "Quality pass" uses `failed_quality`, and that list includes **provisional**-tier checks (`trailing_silence`, `start_level`, `clicks`, `register_p90`, `metallic_buzz`). 10 plain takes and 1 cover take fail quality on provisional checks alone (p5). This matches the harness's definition, but the docstring should say so; otherwise add a gate-tier-only column. |
| 8 | Low | render_guides.py:151-153,194 | `--acc` is not validated. A typo (`--acc buidl`) writes `NAME_acc-buidl_guide.flac` and `_score.mid` as silent-accompaniment files (the `else` branch), then dies with KeyError at the JSON dict, leaving a guide with no JSON (p3). Also, `--acc` or `--vibrato` as the last argument raises IndexError. Fix: argparse with `choices=`. |
| 9 | Low | render_guides.py:121-124 | `--vibrato` with negative cents gives a negative delay (a look-ahead of up to 1 ms) and the name `_vib-30`. That is harmless, but the "delay >= 0" comment is then false. Fix: take `abs(cents)`, or reject values <= 0. |
| 10 | Low | render_guides.py:169-171 | `--acc build` uses the mix-level piano stem, which already carries the plate reverb send (stages_audio.py:409-410). In cover mode ACE copies the guide, and the harness gates room decay. Consider the dry `audio/piano_raw.wav`, shifted by the logged `piano_shift_ms`, for a dry guide. Also, the stem ends about 2.1 s before the guide (v3b_en_r1f), so the 2 s guide fade acts on zeros there. Harmless. |
| 11 | Low | score_loop.sh:47-61 | The heredoc Python runs without `set -e`. If it fails (for example on a takes JSON that run_ace is still writing, since `write_text` is not atomic), the harness re-runs the previous `batch_pending.csv`. Those results are cached, so this costs a pass and corrupts nothing. Fix: `|| continue`, or have run_ace write via temp file + rename. |
| 12 | Low | score_loop.sh:63 | The STOP file is checked only after a full harness pass, and nothing ever deletes it. A later start of the loop runs one pass and exits. Fix: `rm -f` the file at start, and check it before the pass as well. |
| 13 | Low | render_guides.py / run_ace make_tag | If a guide is re-rendered under the same name (rebuilt draft, other settings), run_ace skips the takes that already exist, because the tag holds only the guide name. Old takes then sit under a guide they were not made from. The harness re-keys on the score's sha, so the scores update but the audio does not. Fix: add a short hash of the guide FLAC to the tag, or refuse to overwrite an existing guide name. |
| 14 | Low | build_guide.sh:22-23 / build.py:186-187 | With `piano_mapped.mid` = the score MIDI, `pedal_quality` scores the deterministic pedal. When its clean fraction is >= 0.9 the tempo log says `"pedal": "pianist-transformer"`, though the pedal is the deterministic one. Cosmetic. |

## Checked and found correct

- **Vibrato math (p1).** `A = (2**(c/1200)-1)/(2π·5.5)` gives an upward peak of exactly +c cents and a downward peak of slightly more (-51.5 c for 50 c, by construction of `1 - A·w`). Measured with the analytic signal: +52/-53 c at 50, +32/-31 c at 30, within the estimator's ripple. For positive cents the delay is `A(1+sin)`, which is >= 0, at most 1.7 ms and 0.85 ms on average at 50 c. The onset shift is 0.8 ms, under one score-MIDI tick (1.9 ms at 66 bpm), so score alignment is unaffected. `left=0.0` adds no click.
- **Score MIDI vs audio (p2).** The acc-none guide's RMS envelope correlates best with the score's note activity at 0 ms lag. `write_midi` shifts both by `t_from`, and onsets are exact in seconds whatever the build's tempo map is.
- **`--acc build` slicing (p3).** The guide has exactly `seconds*SR` samples. The piano stem is sliced from `round(t_from*SR)` and zero-padded to `total` (the `max(0, …)` pad is right even when the stem is longer). The slice is the same as the vocal's.
- **Naming.** The suffix order is `NAME[_acc-K][_vib<c:g>]`. Defaults give the bare name, and build_guide's `_t<TESS>` tag comes first.
- **Paths.** The JSON `audio`, `score_midi`, `vocal_stem` and `build` are absolute (p3). The `out` and `build` arguments are `.resolve()`d, so build_guide's relative `$OUT` is fine.
- **build_guide.sh quoting and arrays.** The box runs bash 5.3.9. `"${targs[@]}"` on an empty array under `set -u` expands to nothing, with no stray empty argument (p6); this needs bash >= 4.4. `${tess:+_t$tess}` is correct. Each stage ends in `|| exit`.
- **Skipping the perform stage.** This works. Only `stage_tempo` reads `midi/piano_mapped.mid` (`read_tempos`, `pedal_quality`, `write_piano`), and nothing reads `logs/perform.json` (grep over scripts/music_symbolic). `--from tempo` does not check for or re-run earlier stages, and `write_piano` reads the file's own ticks_per_beat. On resume, `resolve_key` re-derives the transposition from `--tessitura`, finds the same value as `score.json`, and passes. The `_t67` builds exist and their `perform.json` holds the skip note.
- **score_takes / score_loop inputs.** `lang = song.split("_")[-1]` gives en/ru for `v3_*` and `v3b_*`. `audio` and `score_midi` are absolute (run_ace `guide_path`), and `lyrics` is REPO-anchored. `status != success` cannot occur in `takes/`, because run_ace writes the JSON only on success. Re-scoring duplicates is cheap: the harness skips rows with the same version and inputs key, and the aesthetics scores are cached by sha. Labels match between the two scripts (filename stem = `tag`).
- **tables cell key and ranking.** `re.sub(r"_s\d+$", "")` strips only the trailing seed. The ranking key is ordered as documented (quality fail, content fail, -dit, -recall; False sorts first). Every dims key that tables reads exists in v1.4 JSONs, and a missing one becomes None, then "-".

## Suggested fixes, in priority order

1. render_guides: drop `kind == breath` notes. Either parse `logs/score.json` `vocal` instead of the MIDI, or skip notes whose lyric meta is `AP` in `midi_notes`. Use that note list for `shift_bars`, `first_note_s`, the stats and the score MIDI. Re-render the v3 guides and note that the cover takes rendered so far used a 2-bar intro.
2. tables: rank within (song, mode), or report melody-gate status in its own column so that plain and cover are compared on the same gates.
3. score_loop: treat `.error.txt` as terminal (or retry at most N times), and rebuild `results.csv` from all the JSONs.
4. render_guides: use argparse, with `choices` for `--acc` and a positive `--vibrato`.

## Disposition (parent agent, 2026-12-20)

- M1 breath notes: fixed in `render_guides.py` (`sung_notes`, breaths dropped by score.json onset). Existing guide
  audio is kept (takes were made from it; v3 guides therefore have a 2-bar intro, first sung note 7.5 s, v3b 1 bar).
  `scripts/sung_score.py` wrote `guides/*_score_sung.mid` on each guide's own time origin; the picks are re-scored
  with these (report.md, *Picks*). Probe p2 is the regression check.
- M2 mixed ranking: `tables.py` now ranks within song + mode (plain / cover).
- M3 endless retry: `score_loop.sh` counts `<label>.error.txt` as done.
- M4 results.csv: documented; nothing reads it (tables.py reads the JSONs).
- L8 `--acc` validated. Other Lows noted, not changed (cosmetic or harmless, see above).
