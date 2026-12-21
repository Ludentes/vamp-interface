# Final fix report
All seven items done. RED before code: 9 new tests failed (5 cli, 4 config); GREEN after: full suite 122 passed.
1. cmd_score: ImportError -> CliError "... (install it with: uv sync --extra models)", ValueError -> CliError; exit 2, no traceback. Tests: test_score_missing_models_extra_is_plain, test_score_non_midi_score_is_plain.
2. config name whitespace -> ConfigError naming name. Test: test_whitespace_name (3 cases).
3. KNOWN_EXTRAS=("songeval",); unknown extras -> ConfigError listing known. Test: test_unknown_extra.
4. Other per-take exceptions logged to stderr and <score>/failed.txt (label<TAB>Type: first line), run continues, exit 1 if any failed. failed.txt removed on clean run. Test: test_one_bad_take_does_not_abort. (ImportError/ValueError stay run-level aborts: they are not per-take problems.)
5. pick reads labels from results.csv only. Test: test_pick_ignores_stale_json; test_pick_corrupt_score_file adjusted to list the take.
6. JSON written with evaluate._np. Test: test_score_json_is_numpy_safe (np.float32).
7. docs/backlog.md GPL entry rewritten as decided.
Commits: cabe590, plus a follow-up test fix (see git log).
