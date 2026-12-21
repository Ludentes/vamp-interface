# diffsinger_arch progress

- 2026-12-21: dumped ONNX I/O for all 4 banks (onnx_io.txt, onnx_io_chiaki.txt), backbone probe (backbone_probe.txt), layer probe (layer_probe.txt), speaker-input trace (spk_trace.txt), CHiAKi graft probe (chiaki_graft_probe.txt).
- 2026-12-21: embed geometry + shared-base weight test (embed_weight_probe.txt): acoustic/variance/pitch/dur models independently trained (median tensor cosine ~0), vocoders share the openvpi base (0.988). Embed spaces private (cross-bank cosine ~0).
- 2026-12-21: saved 24 openvpi/DiffSinger sources (docs/research/sources/2026-12-21-diffsinger-architecture).
- 2026-12-21: render probe (render_probe.py) on CPU: 9 Frankenstein combos (c01-c09) and 8 travel arms (t01-t08) into listen_wav/ (git-ignored wav) and listen/ (320k mp3, metadata stripped, git-ignored); renders.jsonl / listen/clips.jsonl describe each clip.
- 2026-12-21: Whisper medium CPU intelligibility (asr_probe.py -> asr.txt), travel projection (travel_probe.py -> travel_probe.txt), run-to-run noise floor (noise_floor.py -> noise_floor.txt, reruns in listen_wav_rerun/).
- 2026-12-21: saved community sources (chiaki-vocoder, OpenUtau-chiaki, RVC_IN_OPENUTAU, Awata repo, Groningen thesis); SOFA and KakaruHayate DiffSinger-mod READMEs 404.
- 2026-12-21: wrote docs/research/2026-12-21-diffsinger-voicebank-architecture.md + topic/backlog/changelog; report.md here.
