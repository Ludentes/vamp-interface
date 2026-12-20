# Documentation changelog

Major documentation changes, newest first. Research docs are append-only evidence. The topic indexes in
`docs/research/_topics/` hold current beliefs.

## 2026-12-20 — music: song-spec scorer and drafting comparison

- **New:** `docs/research/2026-12-20-song-spec-scorer-design.md` (gates, scores, selection, calibration)
  and `docs/research/2026-12-20-song-spec-drafting-comparison.md` (author drafts vs YuE2, N=3 and N=16).
- **Changed:** the scorer design's G2 row now records the one-transposition revision.
- **New guide:** `docs/runbooks/song-spec-scorer-manual-verification.md`.
- Topic index `music-generation.md` updated.

## 2026-12-20 — music: studio-style pipeline redesign

- **New:** `docs/research/2026-12-20-music-studio-pipeline-design-v2.md`. A symbolic song spec drives a rendered
  piano, a score-sung guide vocal and patched RVC. It contains:
  - the decision record (mel stays inside the synthesizer);
  - the spec schema;
  - top and fallback per stage;
  - the parameter table;
  - the checks against the spec;
  - the theory layer;
  - the Wyschnegradsky branch.

  It supersedes v1 (`...-design.md`, kept).
- **New:** `docs/research/2026-12-20-rvc-ab-round-1.md`. Cleaned vs original vocal, RVC settings, and the `RVC_FIXES`
  patch. It covers the results, the flaw in the click metric, process lessons and the listening-test procedure.
- **New reports and source archives:**
  - `sources/2026-12-20-music-pipeline-arch/`: ACE-Step 1.5, RVC and RoFormer separation, code vs paper;
  - `sources/2026-12-20-conditioned-vocal/`;
  - `sources/2026-12-20-symbolic-music/`;
  - `sources/2026-12-20-music-theory/`.
- **Corrected:** `2026-12-20-music-pipeline-shard-run.md` and `2026-12-20-music-postprocessing-approach.md` now carry
  a header note. Their click counts include onsets after silence, and the RVC bugs found later apply to their runs.
- **Updated:**
  - `_topics/music-generation.md`: current belief, read-first list, next steps;
  - `scripts/music_pipeline_shard/README.md`: the cleaning and A/B runbook, and the shard gotchas.
