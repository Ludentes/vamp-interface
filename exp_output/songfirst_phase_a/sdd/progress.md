# SDD ledger — plan: /home/newub/w/vamp-interface/docs/superpowers/plans/2026-12-21-songfirst-repo.md

Scope: Phase A only (Tasks 1–7). Spec: /home/newub/w/vamp-interface/docs/superpowers/specs/2026-12-21-music-repo-design.md.
Repo /home/newub/w/songfirst, branch phase-a off main (main = one commit, .gitignore with .superpowers/).
Execution: subagent-driven — tasks share config/measure/pick interfaces and the repo goes public later.
Kirill approved "Start phase A" incl. creating the private GitHub repo.

## Pre-flight scan

| Tasks | Shared file / interface | Finding |
|---|---|---|
| T1 | .gitignore | main already has `.superpowers/`; T1 must keep it when adding the audio list |
| T1 self | step 5 gh repo create | outward action; controller runs it after the T1 review, not the implementer |
| T2 self | tests vs fixture | fixture tests/fixtures/minimal/song.toml must exist; consistent |
| T2→T4 | SongConfig.extras → evaluate(extras=) | consistent (dict[str,bool]) |
| T4 self | port of scripts/music_eval | source has personal names / home paths in aesthetics.py, audio.py, gates.py, spectral.py and the test; port must strip them (global constraint) |
| T4 self | deps | harness imports torch, soundfile, audiobox_aesthetics; CPU CI must not need torch/whisper/audiobox |
| T5 self | rank rule vs picks.py | plan lists a rule; spec says ranking rule = shared picks.py |
| T4/T5→T6 | evaluate, check, rank | consistent names |
| T6 self | node names | live names: AceStepCoverControl, AceStepLyricCoverage (plan said "the AAS node") |
| T7 self | save_source.py fetches external URLs | auto-mode rule on scripts/ vs non-owner hosts may block |

## Rulings

- Ruling: controller, not implementer, runs `gh repo create songfirst --private` and pushes, after T1 review — outward action approved by Kirill, keep it in one hand — cost if wrong: none.
- Ruling: ported code is scrubbed of personal names, home paths and the private example song at port time (T4, T5), not only at T7's scan — global constraint — cost: small rewording.
- Ruling: heavy model deps (torch, openai-whisper, audiobox_aesthetics, GigaAM) go in an optional dependency group `models`; base install + tests run without them, model-using code imports lazily and tests stub it — CPU CI per spec — cost if wrong: an extra install step for makers, documented in GUIDE.
- Ruling: T5 ranking follows the shared picks.py; if it differs from the plan's list, picks.py wins and the test pins picks.py's order, noted in the report — spec names picks.py — cost: plan text stale.
- Ruling: T6 doctor checks node classes AceStepCoverControl and AceStepLyricCoverage — live NODE_CLASS_MAPPINGS — cost: none.
- Ruling: T7 runs last; if save_source.py is blocked, report to Kirill and do the rest.

## Progress
- T1 dispatched (base 66e5516, implementer sonnet)
- Ruling: subagent commits keep their own model's Co-Authored-By trailer (e.g. Sonnet 5.5) — it is accurate attribution — cost: none.
- Task 1: complete (commits 66e5516..c929b22, review clean); GitHub opcheese/songfirst PRIVATE, main + phase-a pushed
- T2 dispatched (base c929b22, sonnet)
- Task 2: complete (commits c929b22..8c26f9b, review clean after one hardening round). Parked Minor (final review): wrong-type name/lyrics reported as "is required"; whitespace-only name accepted.
- T3 dispatched (base 8c26f9b, sonnet)
- Task 3: complete (commits 8c26f9b..f446283, review clean after one hardening round: no redirects, scrubbed 4xx body). Parked Minor: non-UTF-8 test uses a BOM (exercises JSONDecodeError path), e.read()[:2000] -> read(2000), request-level ValueError mislabelled "not JSON", trailing ": " on empty body. Empty key is rejected by _env (checked).
- T4 dispatched (base f446283, opus)
- Ruling (T4): SongEval deps in their own `songeval` extra — keeps the non-commercial scorer out of `models` too — cost: one more extra name in GUIDE.
- Ruling (T4): two Whisper hallucination markers that were real people's subtitle handles are dropped (no named people) — cost: a rare hallucinated credit line is not filtered; parked: generic pattern later.
- Ruling (T4): `models`/`songeval` extras locked but not installed here — verified in Phase B/C clean-machine run — cost: a version clash found later.
- Ruling (T4): GigaAM as a git dependency is fine — we distribute on GitHub, not PyPI.
- Ruling (T4): only MIDI scores accepted (music21 ABC/MusicXML route dropped) — the pipeline's kappa reference is MIDI.
- T4 fix round 1: Important — batch reuse key ignores extras (SongEval dropped/leaked); Minor — batch row without lang, cache_dir expanduser. Resumed implementer.
- Task 4: complete (commits f446283..5effd37, review clean after fix round 1). Parked Minor: plain reuse leaves a hand-edited stray songeval in stored JSON (CSV is clean); test name at test_harness.py:311 exercises recompute not refresh; unused `calls`. Open for Phase B/C: install + run `models`/`songeval` extras (torch 2.16, transformers 4.46, audio-separator 0.49 API, in-process audiobox GPU residency).
- T5 dispatched (base 5effd37, sonnet)
- Task 5: complete (commits 5effd37..29d9866, review clean after one polish round). Parked Minor: test_rank_tolerates_none_lists asserts length only. Open for Phase B: real-model paths of note_register/line_melody/guide_leak untested without extras; pitch_motion expects a dry vocal.
- T6 dispatched (base 29d9866, sonnet)
- Ruling (T6): LLM env check becomes required (compose needs it; doctor is for a full run); separation-model env stays optional (separator downloads its model) — cost: doctor red for a maker who only scores.
- T6 fix round 1: Important — LLM check required + real run_checks exit test; Minor — corrupt score JSON, HTTPException, no proxy for loopback, lambda. Ruling: external locations via env vars only in Phase A (config.toml file deferred; constraint allows any of the three sources) — cost: makers set env vars or a .env.
- Task 6: complete (commits 29d9866..70341cc, review clean after fix round 1).
- T7 dispatched (base 70341cc, opus)
- T7 note: stray `./~/songs cache` was left by the T4 cache test run before its expanduser fix (06:01); the test patches HOME now; removed.
- Ruling (T7): licence-required credit lines naming third-party authors (e.g. the Salamander piano's CC-BY credit) are kept — attribution the licence demands is not personal data about our users/listeners — cost: none.
- Kirill (2026-12-21): ComfyUI nodes ship separately (songfirst-comfyui, GPL-3.0); main repo Apache-2.0 over the HTTP API; allow commercial use wherever we can. Apply to THIRD_PARTY/backlog/README in the T7 fix round.
- Task 7: complete (commits 70341cc..d48aa21 + doctor hint d6804fe; review approved; fix round applied user licensing decision).
- Final review: needs fixes (1 Important: score crashes raw without models extra / non-MIDI score). Fix wave dispatched with: Important + whitespace name + unknown extras + per-take failure + pick ranks latest results.csv + numpy-safe JSON + backlog GPL decided. Deferred to Phase B (ruled): pYIN fallback not recorded; doctor lacks separator/torchcrepe/audiobox checks; GUIDE.md stub.
- Ruling (final fix): ValueError/ImportError from evaluate abort the score run (exit 2, run-level: missing extra, non-MIDI score); other per-take exceptions go to failed.txt, run continues, exit 1 — cost if wrong: a take-specific ValueError stops the whole run with a clear message.
- Final fix wave verified (cabe590..e87f63e). Parked Minor, ruling: doubled install hint; stale ranking after a run-level abort (consistent files); _np lacks np.generic fallback (no harness value hits it today) — all go to Phase B's first task.
- Phase A complete.
