# Progress: English twin of jazz_ru_v6

- 2026-12-23 04:41 read the recipe, the EN voice doc and the RU scripts. EN voice config found: `exp_output/guide_pitch_p1/scripts/cfg_pexp100.json`. No `pitch_vowels` needed: Awata types every en/ vowel as a vowel (`probes/en_vowel_types.py`).
- 2026-12-23 04:43 v1 composed and checked (music identical to the Russian song); then told to build v2 instead. v1 has no sung build.
- 2026-12-23 04:45 v2 composed, music identical; sung build started (engine was free). Probed how earlier English covers sang 'Umka': see report.md.
- 2026-12-23 04:46 v2 normal built. Found: the engine sings the article "a" as its phoneme en/a; hint added in english.py, both versions will be rebuilt. The band equals the newest Russian build (jazz_ru_v6_hard), not the first one, made before two band fixes.
- 2026-12-23 04:55 v2 rebuilt with the article fixed, normal and square; all guide checks pass. Report written. No covers run.
