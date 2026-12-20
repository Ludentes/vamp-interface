# Review round 1 (independent subagent, 2026-12-21): staged.py / staged_run.py changes, ace_common.py, run_ace.py

Saved by the parent from the reviewer's hand-back. Probes: `probes/p1_syllables.py`, `p2_timbre_tag_collision.py`,
`p3_reuse_revalidates_later_stages.py`. Tests at review time: tests/music_spec 112 passed, 3 skipped.

| # | Sev | Finding | Action |
|---|---|---|---|
| 1 | High | run_ace `make_tag` cover branch used `Path(timbre_ref).stem[:24]`; refs named after plain takes of one cell share that prefix, so a second cover with another ref was skipped as already rendered (p2) | fixed: full stem minus `_00001` + 6-char hash of the resolved path (`timbre_label`); regression test `test_timbre_refs_with_a_shared_prefix_get_different_tags` |
| 2 | Low | plain tag `_d{int(seconds)}` collides for 72 vs 72.5; `--no-aas` / default keyscale not in tag | fixed seconds (`:g`, same tag for whole seconds); test `test_plain_tag_keeps_fractional_seconds`. AAS on/off left out of the tag on purpose (same audio) |
| 3 | Low | guide JSON paths resolved against cwd; earlier guide JSONs used archive-relative paths and a per-variant `seconds` dict | render_guides.py writes absolute paths and scalar seconds; run_ace now resolves relative paths against the JSON's folder (`guide_path`); covered by the cover-workflow test |

Checked and found correct: the assemble chords fix (end-to-end ABC chord order), the relaxed group rule (still
rejects A B C D and A B A C; repeated section names make verse-1 lines partners of verse-2 lines, intended), `--reuse`
re-validates later reused stages against freshly generated earlier ones (p3) and is dropped on restarts, the lead's
`lyrics:` path (relative or absolute) in spec.py / relyme_score.py / qc.py / stages_audio.py, duration-rule syllable
counts (p1), captions match sweep5.sh verbatim, the retry loop.
