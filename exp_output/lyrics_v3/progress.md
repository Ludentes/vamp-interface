- M2: concepts + drafts. A "Umka, I'm here" (night->morning->trouble->open doors), B "Umka keeps the light for you"
  (visitor, guide, night). Coordinator constraints folded in before drafting: no component/tech names, no UI jargon
  (экспонат/локация/объект), site images (one touch, tablet, guide, visitor+portrait, show goes on offline).
- M3: files data/song_spec/lyrics/umka.v3.{en,ru}.txt and umka.v3b.{en,ru}.txt; loader + CMUdict + probe
  (probes/lyric_probe.py) clean; ruaccent (probes/ru_stress_check.py) 2 mismatches in A, both ruaccent errors
  (две́ри acc.pl., до утра́ / с утра́), confirmed by saved Wiktionary entries; B 0 mismatches.
  Outputs: probes/probe_A_r1.out, probe_B_r1.out, ru_stress_A_r1.out, ru_stress_B_r1.out.
- M4: report.md started (rules, concepts, draft-1 revision log); reviewers (EN editor, RU native ear) dispatched blind to notes.
- M5: reviews in (both pick B); folded in (table in report.md); B promoted to umka.v3 (main), A to umka.v3b (alt).
- M6: final checks clean (loader, CMUdict, probe, ruaccent: one known ruaccent error «две́ри»); report.md finished
  with plain reading copies. Done; nothing committed (parent commits).
