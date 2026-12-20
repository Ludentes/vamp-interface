# Umka songs, symbolic route: the rendered files

Mastered at -14 LUFS / -1 dBTP. Audio is git-ignored; rebuild with `../reproduce.sh`.

| File | Role | Draft | Rating | QC |
|---|---|---|---|---|
| `umka_ru_final_ru_s5.flac` / `.mp3` | final | `data/song_spec/drafts/yue2/ru_s5.abc` | approved, 4.9 | pass |
| `umka_en_final_en_s5.flac` / `.mp3` | final | `data/song_spec/drafts/yue2/en_s5.abc` | approved, 4.6 | pass |
| `umka_ru_alt_candidate_ru_S3.flac` / `.mp3` | candidate | `data/song_spec/drafts/staged/ru_S3.abc` | unrated | pass |
| `umka_en_alt_candidate_en_S2.flac` / `.mp3` | candidate | `data/song_spec/drafts/staged/en_S2.abc` | unrated | pass |
| `umka_{ru,en}_ace_reference_best_of_16.flac` | reference | ACE-Step 1.5 turbo, umka verse + chorus, seed 115 picked by the lyric-coverage score among 16 (`exp_output/ace_aas/`) | — | — |

The ACE references do not follow the drafted melody (ACE writes its own); they are here because they are far
easier to understand (English word recall 0.80 vs 0.40–0.46 for the symbolic songs; see
`docs/research/2026-12-20-final-songs-build-decisions.md`).

Stems (vocal with reverb, piano with reverb, dry vocal) are in `../<song>/final/stems/`.
Credits and licences: `CREDITS.md`.
