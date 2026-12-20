# Umka songs, symbolic route: the rendered files

Mastered at -14 LUFS / -1 dBTP. Audio is git-ignored; rebuild with `../reproduce.sh`.

| File | Role | Draft | Rating | QC |
|---|---|---|---|---|
| `umka_ru_final_ru_s5.flac` / `.mp3` | final | `data/song_spec/drafts/umka_v2/ru_s5.abc` | melody approved, 4.9 | pass |
| `umka_en_final_en_s5.flac` / `.mp3` | final | `data/song_spec/drafts/umka_v2/en_s5.abc` | melody approved, 4.6 | FAIL: master_clicks |
| `umka_ru_alt_candidate_ru_S3.flac` / `.mp3` | candidate | `data/song_spec/drafts/umka_v2/ru_S3.abc` | unrated | FAIL: master_clicks |
| `umka_en_alt_candidate_en_S2.flac` / `.mp3` | candidate | `data/song_spec/drafts/umka_v2/en_S2.abc` | unrated | pass |
| `umka_ru_awata_voice_candidate_ru_s5_awata.flac` / `.mp3` | voice_candidate | `data/song_spec/drafts/umka_v2/ru_s5.abc` | A/B: other voice | FAIL: master_clicks |
| `umka_en_awata_voice_candidate_en_s5_awata.flac` / `.mp3` | voice_candidate | `data/song_spec/drafts/umka_v2/en_s5.abc` | A/B: other voice | pass |
| `umka_ru_v1_ru_s5_v1.flac` / `.mp3` | v1 | `data/song_spec/drafts/yue2/ru_s5.abc` | A/B: previous final | pass |
| `umka_en_v1_en_s5_v1.flac` / `.mp3` | v1 | `data/song_spec/drafts/yue2/en_s5.abc` | A/B: previous final | pass |
| `umka_ru_alt_v1_ru_S3_v1.flac` / `.mp3` | v1 | `data/song_spec/drafts/staged/ru_S3.abc` | A/B: previous candidate | pass |
| `umka_en_alt_v1_en_S2_v1.flac` / `.mp3` | v1 | `data/song_spec/drafts/staged/en_S2.abc` | A/B: previous candidate | pass |
| `umka_ru_ace_reference_best_of_16.flac` | reference | ACE-Step 1.5 turbo, umka verse + chorus, seed 115 picked by the lyric-coverage score among 16 (`exp_output/ace_aas/`) | — | — |
| `umka_en_ace_reference_best_of_16.flac` | reference | ACE-Step 1.5 turbo, umka verse + chorus, seed 115 picked by the lyric-coverage score among 16 (`exp_output/ace_aas/`) | — | — |

v2 vs v1 (what changed and why): `ru_diction/report.md`.

Stems (vocal with reverb, piano with reverb, dry vocal) are in `../<song>/final/stems/`.
Credits and licences: `CREDITS.md`.
