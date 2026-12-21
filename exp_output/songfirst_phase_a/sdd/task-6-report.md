# Task 6 report: doctor and CLI

Commit 1e9c9bd (not pushed). Files: src/songfirst/doctor.py, src/songfirst/cli.py, tests/test_doctor.py, tests/test_cli.py.

RED: both new test files failed at collection (modules missing). GREEN: 12 new tests pass; full suite 110 pass (was 98).

Doctor checks: ffmpeg, LLM env (optional), ComfyUI reachable, the two nodes (fix names comfyui/ace_cover_control and comfyui/ace_lyric_coverage), ACE checkpoint (env SONGFIRST_ACE_CHECKPOINT), faster-whisper (find_spec), GigaAM (required only for ru song), separation model (optional), SongEval (optional, commercial_ok=False). ComfyUI HTTP uses urllib with 3 s timeout; tests use a local http.server. No subprocess used.
CLI: doctor [song], score song [--takes] [--score], pick song. ConfigError/CliError print one line to stderr, exit 2.

Concerns / choices:
- LLM env and separation model are marked optional (LLM only some stages; separator downloads its model when unset). Flip required if you disagree.
- SongEval OK only when the muq module, SONGFIRST_SONGEVAL_DIR folder and extras.songeval=true are all present.
- score JSON layout: {label, result, checks}; results.csv/ranking.csv columns: label, skipped, kappa, recall, failed_gate, failed_provisional (lists joined by ;).

## Fix round
LLM check now required (test asserts it); real run_checks through main(["doctor"]) exits 1 with ComfyUI down; pick turns corrupt/incomplete score JSON into a CliError naming the file (exit 2); _object_info ignores proxy env (ProxyHandler({})) and catches HTTPException, with a proxy-env test; `add` is a local def. Full suite run once after the fixes.

## Follow-up
Node fix text now points to the separate songfirst-comfyui repository (folders ace_cover_control / ace_lyric_coverage); test_nodes_missing updated. Full suite passes.
