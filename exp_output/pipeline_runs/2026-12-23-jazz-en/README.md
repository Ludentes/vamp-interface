# Pipeline run: jazz in English, 2026-12-23

The English twin of `../2026-12-23-jazz` (`jazz_ru_v6`): the same tune, chords, rhythm, form, key and tempo, new words. Audio,
`.ustx` and `builds/*/openutau/` are git-ignored.

- **New words, one command:** `bash exp_output/pipeline_runs/2026-12-23-jazz-en/scripts/version.sh v3` reads
  `exp_output/fundamentals_acceptance/jazz_en/umka_jazz_en_v3.en.txt`, composes and checks the normal and the square version,
  waits for the singing engine, builds the guides and checks them. It runs no covers.
- **Covers:** `scripts/covers.sh` (the shard; settings and their sources are in its header). Example:
  `bash exp_output/pipeline_runs/2026-12-23-jazz-en/scripts/covers.sh exp_output/pipeline_runs/2026-12-23-jazz-en/lyrics/umka_jazz_en_v2.en.txt en2d:jazz_en_v2_d_acc-texture en2sq:jazz_en_v2_square_d_acc-texture`
- `drafts/`, `lyrics/`: the song as text, per version
- `builds/`, `guides/`: score stage and sung guides (`scripts/build.sh`; `_d_acc-texture` = carved band without bass, `_v_acc-none` = voice only)
- `results/`: `guide_check_*.txt`, `words_*.md` (sung phonemes against CMUdict), `umka_vowel_*.txt`; scores of the covers later
- `takes/`, `aas/`: covers; `logs/`: raw output; `probes/`: one-off measurements
- `scripts/build_en.py`, `scripts/run_cover_en.py`: the shared build and cover drivers with this song's pronunciations for the
  singer and optional respellings for ACE; the shared files are not changed
- The other scripts are the Russian run's, with this folder's path
- Checks and same-music proof on the draft: `exp_output/fundamentals_acceptance/jazz_en/run_checks_en.sh`
