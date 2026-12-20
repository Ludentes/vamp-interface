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
5. `build_workflow.py en|ru workflows/2_pipeline_<lang>.json`, then
   `uv run --with websocket-client python run_prompt.py --workflow ... --out exp_output/music_pipeline_shard/<run>`.

Rendered audio is git-ignored (`exp_output/music_pipeline_shard/**/*.flac`): the songs name a real person.

## Vocal cleaning and the RVC A/B round (2026-12-20)

Results and interpretation: `docs/research/2026-12-20-rvc-ab-round-1.md`. To rerun:

1. `sep_setup.ps1`: separate venv `C:\lab\music\sep\.venv` with torch cu128 and `audio-separator[gpu]` 0.49.1, plus
   `audioread`, an undeclared dependency. Writes `models.json` (the model list) and a freeze.
2. `clean_vocals.py` (run through `clean_run.ps1`, detached): Kim FT2 bleedless (unwa) → anvuew de-reverb (less
   aggressive). Every stem is kept, plus `clean_log.json` with the model sha256s. Gabox denoise-debleed was removed
   because it is an instrumental-target model. Models download to `C:\lab\music\sep\models`, about 1 MB/s.
3. `patch_rvc_fixes.py <TTS-Audio-Suite dir>`: idempotent. It adds six fixes gated by `RVC_FIXES=1`: f0 bins 1100 Hz,
   ContentVec layer 12, index k=8, normalise only on overflow, seed 1234, RMVPE threshold 0.3 plus a 5-frame median.
   Without the variable the pack behaves as stock. The resulting diff is `rvc_fixes.diff`. It keeps CRLF files CRLF.
4. `build_rvc_ab.py <lang> <input_file> <input_tag> <dir>` writes one RVC-only workflow per arm. Arms ending in
   `fixed` must run on a server started with `RVC_FIXES=1`.
5. `run_ab.ps1 [-Only all|stock|fixed]`, launched with
   `launch.ps1 -Script C:\lab\music\scripts\run_ab.ps1 -ScriptArgs "-Only stock"`. It patches, stages the inputs,
   starts ComfyUI on 8189 with `RVC_FIXES=0`, queues the stock arms, then restarts with `RVC_FIXES=1` for the fixed
   arms. The restart also defeats ComfyUI's cache, because S1 and S4 have identical node inputs. Status goes to
   `C:\lab\music\logs\ab_status.txt`.
6. On this PC, `ab_prepare.sh exp_output/music_pipeline_shard/ab1` lays out the files and masters every arm with
   `postprocess.py`. Then
   `uv run --with soundfile --with numpy --with scipy --with pyloudnorm python -I ab_eval.py <ab_dir>` scores the arms
   and builds `blind/<lang>/A..H.flac` plus `blind/KEY.json` (git-ignored until the listening test).
   `gated_clicks.py` counts clicks inside audible passages only.

### Shard gotchas learned the hard way

- **Never drive a long job from the ssh session.** Use `launch.ps1`, which goes through `Win32_Process Create`, so
  the job survives this PC turning off.
- **Don't write inline `powershell -Command "..."` with pipes, `$_` or nested quotes.** It breaks, and the error
  arrives as cp866 mojibake. Ship a `.ps1` and run it with `-File`. `ps_check.ps1` is a template for read-only
  inspection.
- **`Get-ChildItem -Filter` does not understand `[0-2]`.** Use `Where-Object { $_.Name -like ... }`, and fail if the
  match set is empty.
- **Set `PYTHONUNBUFFERED=1` for a server whose output is redirected and which is later killed.** Otherwise the stdout
  log is empty.
- **Big HF downloads through audio-separator run at about 1 MB/s and can stall.** Delete `*.partial` and relaunch.
- **Pull logs back with `scp` and grep them locally.** PowerShell `Out-File` writes UTF-16, so decode with
  `iconv -f utf-16`.
