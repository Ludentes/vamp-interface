# Electro-swing acceptance run: Compose stage report

Plan: `docs/superpowers/plans/2026-12-21-electro-swing-acceptance-run.md`, section *Compose*. Progress log: `progress.md`
(this folder). No GPU, no audio: the guide render waits for the EN/RU guide-fix results.

## Outcome

Both languages have a draft that passes every electro_swing stage validator and every score_spec gate, G6_pushes
included. EN and RU share one melody.

| Draft | Key, bpm | Validators (plan/harmony/skeleton/rhythm/surface) | Gates | Pushes | text / melody / rhythm / harmony | phrase_check |
|---|---|---|---|---|---|---|
| **es_en_a1** (chosen EN) | Gm, 122 | 0/0/0/0/0 | all pass | 16 of 92 (17 %) | 1.00 / 0.96 / 0.60 / 0.86 | 0 findings |
| es_en_a2 (alternative) | Cm, 122 | 0/0/0/0/0 | all pass | 20 of 92 (22 %) | 0.95 / 0.93 / 0.90 / 0.94 | 0 findings |
| **es_ru_a1** (chosen RU) | Gm, 122 | 0/0/0/0/0 | all pass | 12 of 81 (15 %) | 1.00 / 0.96 / 0.74 / 0.87 | 0 findings |

The push cap is 30 %. Each draft has 24 lines, 2 bars per line, 48 bars. Each 4-line section is 8 bars, which meets
the style's multiple of 8. A draft lasts 94.4 s, or 102.3 s with the build's 2-bar intro and outro.

- **EN choice.** score_spec `select` over the two EN drafts picks es_en_a1 (`logs/select_en.json`). Only a1 stays
  within the 0.05 band for text and for melody.
  - es_en_a2 scores higher on rhythm and harmony. Its chorus also sits higher (C5 to F5 against the verse's D4 to
    G4), so the chorus lifts more.
  - a2 is kept in `drafts/` in case the listening calls for that lift. A matching RU draft would need a `--reuse`
    run from a2, about 1 to 2 minutes of composer time.
- **RU.** es_ru_a1 was composed with `--reuse staged/es_en_a1/artifacts.json`, the final_v3 method.
  - The plan, harmony, skeleton and surface stages were reused unchanged. The rhythm was repaired in one round
    (6 violations before, 0 after).
  - Against EN: the same plan and harmony, the same pitches on 24 of 24 lines, the same rhythm on 18 of 24 lines.
- **Attempts used.** 2 for EN and 1 for RU, all passing. No third attempt was needed.

## Pushes: where they land

Pushes were probed on the CPU: `probes/push_landing.py`, output in `probes/out/push_landing_<name>.json`. The probe
reads the build's vocal events at a flat 122 bpm.

- Every pushed syllable was found in the built vocal: EN 16/16, RU 12/12.
- Each one starts an eighth (246 ms) before its beat. Each is held over that beat with no breath or other note
  before it.
- A kick falls on every felt beat, and an accompaniment stab on every push onset.
- **Placement.**
  - All pushes are in the two verses, on beat 1 (from 4.5 of the bar before) and beat 3 (from 2.5).
  - The chorus and bridge have none. The chorus is straight trochees on the beat.
  - EN pushed syllables include qui(et), room, dark, frame, por(trait), smiles, say, name. RU examples: тень,
    зал, свет, мрёт.
- These are the times the timing spike and the push-kept check should look for in the guide and the covers. The
  per-syllable times are in the probe JSON (verse 1 EN: 5.656 s → 5.902 s and onward).

## Score-side artefacts

The builds ran `build.py --tempo flat --to tempo`, with CUDA hidden, into `builds/<name>/`. Only `logs/*.json` is
tracked; the MIDI and MusicXML are git-ignored by `builds/.gitignore`.

- Texture electro_swing: 208 kicks and 104 claps, 0 beats without a kick, claps only on 2 and 4.
- No pedal. The perform stage copies the score MIDI, and the tempo is flat 122.
- The default tessitura transposes the song −3 (Gm → Em), which puts the vocal at A3–A4 (MIDI 57–69).
  - final_v3 found that ACE does not sing this voice lower than about F#4. The render stage should set
    `--tessitura` from the guide-fix results (final_v3 also built t66 and t67 guides).
  - The draft can be rebuilt from `score` with any tessitura in under a second.
- Lead sheets are `drafts/<name>.lead` (+ `.abc`, `.lyrics.json`). MusicXML is at `builds/<name>/score/`, and the
  timing log is `builds/<name>/logs/{score,tempo}.json`.

## Regression and tests

- `python -m scripts.music_spec.style_regression` printed "identical" before and after the runs.
  - The drafts were written to this folder, not to `data/song_spec/drafts/`. The snapshot reads every git-tracked
    draft there, so it is untouched.
  - No composer or snapshot code was changed.
- Suite (`.venv-music/bin/python -I -m pytest tests/music_spec tests/music_symbolic tests/ace_cover -q`): 514 passed
  at the start and 515 after. The extra test came from another agent's commit 197ae2b (`test_voice.py`).

## Notes for the render stage

- Render es_en_a1 and es_ru_a1, or es_en_a2 plus a RU reuse of it if the chorus lift is wanted.
- The build's score, perform and tempo stages are done. The render resumes with `--from vocal` once the voice config
  and tessitura are fixed. If the tessitura changes, rebuild from `score`.
- `staged_run.py` runs as a module, so it cannot use `-I`. The compose script calls the fixed venv without `-I`.
  Tests use `-I` as required.
- `*.run.log` files are git-ignored. The same per-round numbers are in each run's `log.json`.

## Files written (all in `exp_output/electro_swing/acceptance/`)

- `scripts/compose.sh`: the composer call. Song description without people's names, idea "About 122 bpm",
  `--rounds 4`.
- `scripts/check_draft.py`: validators, gates, phrase_check, push list.
- `scripts/shared_melody.py`: EN/RU sharing.
- `probes/push_landing.py` and `probes/out/push_landing_*.json`.
- `staged/<name>/`: every prompt, answer and violation list, with `log.json` and `artifacts.json`. The `*.run.log`
  stdout copies are local only (git-ignored).
- `drafts/es_en_a1.*`, `drafts/es_en_a2.*`, `drafts/es_ru_a1.*`.
- `logs/check_*.json`, `logs/select_en.json`, `logs/build_*.txt`; `builds/<name>/logs/*.json`.
