---
status: live
topic: archived-threads
---

# External archive — rebalance + attention pkls

## What lives where

Archive root (external USB drive, not always mounted):
`/media/newub/Seagate Hub/vamp-interface-archive/`

Layout mirrors the project tree. A file at
`vamp-interface-archive/crossdemo/anger/rebalance/asian_m/foo.pkl`
corresponds to the repo path
`output/demographic_pc/fluxspace_metrics/crossdemo/anger/rebalance/asian_m/foo.pkl`.

## What was archived (2026-04-22)

All `.pkl` files (per-render FluxSpace measurement caches, ~112 MB each) from:

| Source dir | N pkls | Size |
|---|---|---|
| `crossdemo/anger/rebalance/` | 300 | 33 GB |
| `crossdemo/surprise/rebalance/` | 300 | 33 GB |
| `crossdemo/disgust/rebalance/` | 300 | 33 GB |
| `crossdemo/pucker/rebalance/` | 300 | 33 GB |
| `crossdemo/lip_press/rebalance/` | 300 | 33 GB |
| `crossdemo/smile/smile_inphase/` | 330 | 38 GB |
| `crossdemo/smile/jaw_inphase/` | 330 | 38 GB |
| `crossdemo/smile/alpha_interp_attn/` | 660 | 76 GB |
| **total** | **2820** | **~315 GB** |

PNGs, `blendshapes.json`, and `measurement/` content stayed on local disk.

## Why they were safe to archive

All these `.pkl` sources had been compressed to fp16 via
`cache_attn_features.py` into `models/blendshape_nmf/attn_cache/{tag}/{delta_mix,attn_base}.npy + meta.json`
before archiving. The cache preserves `delta_mix.mean_d` and
`attn_base.mean_d` at every (step, block) — the only fields downstream
(`fit_nmf_directions_resid.py`, phase-3 direction-ridge, any future
direction-injection validation) reads. The raw pkls additionally hold
`rms_d`, `steered_at_scale`, and `ab_half_diff` per block, which no
current script consumes.

## Restoring

Re-mount the drive, then:

```bash
ARCHIVE="/media/newub/Seagate Hub/vamp-interface-archive"
REPO_CROSSDEMO="output/demographic_pc/fluxspace_metrics/crossdemo"
rsync -a --info=progress2 "$ARCHIVE/crossdemo/" "$REPO_CROSSDEMO/"
```

The layout mirror means this is a pure overlay — it won't overwrite
anything still on local disk.

## Reason for the archive

Disk was at 11 GB free / 100% used after the 2026-04-22 rebalance
render finished (per-pkl estimate was off by 15× — see
`memory/feedback_disk_preflight.md`). Moving the cached-and-redundant
raw pkls freed ~315 GB without deleting anything.

Useful lifecycle pattern for future bulk renders:
1. Render → raw pkls on local disk
2. Run `cache_attn_features.py` on the new source
3. Verify cache loads (smoke test downstream ridge)
4. Move raw pkls to archive

## Music audio offloaded to the Seagate (2026-12-21)

Disk was at 31 GB free. Large git-ignored audio of finished music spikes was moved to
`/run/media/newub/Seagate Hub/offload/w/vamp-interface/` (same layout) and replaced by symlinks, so paths keep
working while the drive is mounted:

- `exp_output/ace_pauses/audio/{stems,songs,dereverb}`
- `exp_output/ace_stress/audio/{cache,text,cover}` (the stem cache's model symlinks were not copied; the harness
  recreates them)
- `exp_output/ace_aas/audio`
- `exp_output/final_v3/audio/{cover,plain}` (old final_v3 takes; the finals themselves are in
  `exp_output/music_symbolic/finals/`, local)

Copies were checked by file count and total bytes before the local folders were removed. The drive is exFAT: no
symlinks or hard links on it. Current work stays local (ace_en_cover, ace_ru_cover, ace_ru_g4, guide_pitch_p1,
music_symbolic, final_v3 builds and guides). Deleted outright as regenerable: the harness's separated-stem cache
`exp_output/music_eval/cache/sep` (24 GB) and every `aas/*_mats.npz` (7 GB).

Python tests for the music code run in one fixed venv, `.venv-music` (git-ignored), instead of
`uv run --no-project --with torch ...`: each new `--with` mix unpacked another full torch set into the uv cache
(about 22 GB in one day).

music21 is pinned at 10.5.2 in `.venv-music` (the version the composer-fundamentals probes were measured on):
`uv pip install --python /home/newub/w/vamp-interface/.venv-music/bin/python music21==10.5.2`;
`tests/music_spec/test_theory_env.py` fails when the installed version differs.
