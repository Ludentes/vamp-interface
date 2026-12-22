# Shard smoke test (2026-12-22)

`scripts/run_cover_remote.py` on the Windows 3090 shard (192.168.87.25:8188), re-making V1 seed 2
(spike_voice_newlyrics: voice-only jazz guide, stress-fixed lyrics, K=3, acute, jazz_swing, cs 1.0).

| | local 5090 | shard 3090 |
|---|---|---|
| sampling wall time | 3.0 s | 8.7 s |
| ACE line coverage | 0.902 | 0.893 |

Waveform correlation with the local take is 0.967. The two boxes give nearly the same take for the same seed, but not
a bit-identical one. So an arm's seeds stay on one box, or a seed-paired comparison across boxes includes a control
re-made on both.

Setup done: the shard already had the same ComfyUI commit (eee5918) and an identical ACE checkpoint (sha256 prefix
67b0f43a). We copied `ace_cover_control` and `ace_lyric_coverage` into its custom_nodes and restarted the service.
