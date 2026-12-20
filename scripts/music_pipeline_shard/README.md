# Music post-production pipeline test on the Windows shard

Isolated ComfyUI v0.49.0 at `C:\lab\music\ComfyUI` (own uv venv, Python 3.12, torch cu128), port **8189 on
127.0.0.1 only**. The shared service install `C:\comfy\ComfyUI` (port 8188) is untouched; its models are
read through `extra_model_paths.yaml`.

1. `setup.ps1`: uv, ComfyUI, venv, the three packs at pinned commits. Each pack's requirements are installed with
   `constraints.txt` (torch/numpy/transformers held), and `pip freeze` is saved after each into `C:\lab\music\freeze\`.
   Mel-Band weights come from a pinned HF revision with a sha256 check.
2. `rvc_deps.ps1`: **needed.** TTS-Audio-Suite's `requirements.txt` omits the RVC stack (librosa, numba, faiss,
   torchcrepe, resampy, pyworld, parselmouth, torchfcpe); its `install.py` adds them. Without these, RVC fails
   *silently* and returns the input vocals.
3. Put `rmvpe.pt` in place before the first run. The pack downloads it with plain `requests` at ~0.3 MB/s and accepts a
   partial file later. Fetch it with `hf download lj1995/VoiceConversionWebUI rmvpe.pt --revision
   e6d0c1a17da07c33557852f9dfa2bd44cc75737d` (sha256 `6d62215f…c4ec193`) into `models\TTS\RVC\`.
4. `start.ps1`: launch detached (see header). Tunnel: `ssh -f -N -L 8189:127.0.0.1:8189 shard`.
5. `build_workflow.py en|ru > workflows/2_pipeline_<lang>.json`, then
   `uv run --with websocket-client python run_prompt.py --workflow ... --out exp_output/music_pipeline_shard/<run>`.

Rendered audio is git-ignored (`exp_output/music_pipeline_shard/**/*.flac`): the songs name a real person.
