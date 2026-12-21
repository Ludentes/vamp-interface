# diffsinger_arch report (2026-12-21)

The full write-up is `docs/research/2026-12-21-diffsinger-voicebank-architecture.md`. This file lists what the archive holds.

## Files

- `dump_onnx.py` → `onnx_io.txt`, `onnx_io_chiaki.txt`: inputs/outputs, opset, parameter counts of every ONNX in the 4 banks.
- `backbone_probe.py` → `backbone_probe.txt`: backbone and sampler family from node/initializer names (all rectified flow; LYNXNet for Awata/CHiAKi, WaveNet for Oktyabrina/Daisuke).
- `layer_probe.py` → `layer_probe.txt`: initializer shapes per module (encoder 4×384 RoPE, aux ConvNeXt 6×512, flow decoder widths) and first consumers of each graph input.
- `subgraph_probe.py` → `chiaki_graft_probe.txt` (248 hand-made `cw_`/`fr_` nodes in CHiAKi's acoustic), `spk_trace.txt` (speaker vector into Mix-LN of encoder layers 0 and 2 in Awata/Oktyabrina).
- `embed_and_weight_probe.py` → `embed_weight_probe.txt`: embed cosine matrix (within bank 0.55-0.91, across ≈0), per-model embed tables differ, weight cosine between banks ≈0, vocoders 0.988. Reads weights in memory only; nothing written out.
- `render_probe.py` → `listen_wav/` (+ `renders.jsonl`, `variance_curves.npz`), `render_log.txt`; mp3 copies in `listen/` with `clips.jsonl`.
- `asr_probe.py` → `asr.txt` (Whisper medium CPU int8, CER vs "мама мыла раму", spectral centroid).
- `travel_probe.py` → `travel_probe.txt`; `noise_floor.py` → `noise_floor.txt` (`listen_wav_rerun/`).

## Key numbers

- Travel 1_original→4_vivid→5_mature: vowel projections +0.17, +0.50, +0.45, +0.41, +0.65, +0.94 on the original→mature axis; run-to-run noise ±0.15 (one 0.45).
- Extrapolation 2x/3x beyond vivid: projection mean 1.1 / 1.0 (saturates).
- Whisper CER: Awata native 0.00, Awata + CHiAKi vocoder 0.00, Oktyabrina + CHiAKi tension unscaled 1.79 (hallucination).

## Caveats

- Single renders; flow sampler unseeded. Hand-set durations favour Awata. Whisper knows the phrase.
- Clips are private research; Oktyabrina/Daisuke/CHiAKi Frankensteins must not ship.
- Not listened to by a human yet.
