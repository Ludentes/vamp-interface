## High severity

1. **The recorded A/B did not exercise F3, and `index_rate` was effectively inert.**  
   `scripts/music_pipeline_shard/build_rvc_ab.py:36-37` uses:
   ```python
   "index_mode": "auto", "index_file": "", "auto_download": False
   ```
   but nothing verifies that auto-detection found an index. The pinned implementation silently returns no index when detection fails (`nodes/models/load_rvc_model_node.py:332-335`) and again when loading fails (`engines/rvc/impl/vc_infer_pipeline.py:349-373`).

   This is not merely hypothetical: both saved servers report index failure and then proceed:
   - `exp_output/music_pipeline_shard/ab1/logs/comfy-ab-20261220-132622-fix1.out.log:119,132`
   - `exp_output/music_pipeline_shard/ab1/logs/comfy-ab-20261220-132758-fix0.out.log:119,132`
   ```text
   Could not open Faiss index file for reading...
   File index was empty.
   ```
   The stock FCPE arms show the same at lines 198, 208 and 319, 329. Therefore k=1 versus k=8 never ran, and changing `index_ratio` from 0.75 to 0.40 did not test retrieval strength. The S1/S4 comparison covers the other fixes, not the claimed six-fix bundle. The workflow should explicitly select the intended index and fail unless the loaded model records a non-null index.

2. **Failed conversions are followed by `AB DONE`.**  
   `scripts/music_pipeline_shard/run_ab.ps1:42-44,47-51` invokes `run_prompt.py`, logs `$LASTEXITCODE`, and continues regardless:
   ```powershell
   & $SepPy ... run_prompt.py ...
   Say "$name exit $LASTEXITCODE"
   ...
   Say "AB DONE"
   ```
   **Failure scenario:** one prompt times out or RVC returns an execution error. `run_prompt.py` exits 1, the runner processes the remaining arms, stops the server, and emits the same success marker as a complete run. Because output directories are not cleared, a previous FLAC can then be evaluated as the failed arm. Call the existing `Native` check after every prompt and only emit `AB DONE` after all expected arms succeed.

3. **Server readiness can accept the previous server, putting fixed arms on stock code.**  
   `scripts/music_pipeline_shard/run_ab.ps1:23-32` does not wait for the old process to exit, does not check whether the newly started `$p` has exited, and treats any response on port 8189 as proof that the requested server is up:
   ```powershell
   Stop-Process ... -Force
   ...
   Invoke-WebRequest ... /system_stats ...; ... return $p
   ```
   **Failure scenario:** the old server is still terminating, or the new fixed server fails to bind because the old socket remains. `/system_stats` answers from the stock server, `Start-Comfy "1"` reports `server up fix=1`, and S4 is rendered with `RVC_FIXES=0`. Wait for confirmed process termination, reject an exited child during readiness polling, and ensure the responding endpoint belongs to the new PID before queuing arms.

4. **`ab_prepare.sh` can silently promote a stale or unrelated FLAC into an arm.**  
   `scripts/music_pipeline_shard/ab_prepare.sh:10-13` labels data from the directory name, then takes the first FLAC:
   ```bash
   name=${d##*/rvc_${l}_}
   f=$(ls "$d"/*.flac | head -1)
   cp "$f" "$AB/$l/rvc/${name}_00001.flac"
   ```
   It never reads that directory’s `timings.json`, checks `status`, or verifies the downloaded `files` manifest against the requested variant.

   **Failure scenario:** a rerun of `orig_S1rmvpe` fails, leaving its earlier output, or the directory contains outputs from two workflow versions. Preparation succeeds and labels the old/lexicographically-first recording as the new S1 arm. This combines directly with finding 2. Require a successful current manifest and exactly the manifest-declared output; reject extra candidates rather than using `head -1`.

5. **Vocal-cleaning failures still produce `CLEAN DONE`.**  
   `scripts/music_pipeline_shard/clean_run.ps1:3,7-12` sets `Continue`, records native exit codes without acting on them, and always writes the completion marker:
   ```powershell
   $ErrorActionPreference = "Continue"
   ...
   "$l exit $LASTEXITCODE" | Out-File -Append ...
   ...
   "CLEAN DONE" | Out-File -Append ...
   ```
   **Failure scenario:** EN separation fails while RU succeeds, or a model download stalls and Python exits nonzero. The detached job reports `CLEAN DONE`; a subsequent A/B can use missing or stale cleaning inputs. Preserve a failed overall exit status, write `CLEAN FAILED`, and skip completion when either language fails.

## Medium severity

6. **Evaluation accepts incomplete arms and does not regenerate a clean blind set.**  
   In `scripts/music_pipeline_shard/ab_eval.py:52-64`, a missing master merely produces null metrics; only the blind copy/key entry is conditional:
   ```python
   m = analyze(str(master)) if master.exists() else None
   ...
   if master.exists():
       shutil.copyfile(master, dst)
       key[...] = name
   ```
   Existing files under `blind/<lang>/` are never removed. The script then writes results and exits successfully (`ab_eval.py:69-71`).

   **Failure scenario:** one of eight postprocess jobs failed, or an old blind directory is reused with a new seed. Evaluation silently produces seven current copies plus possible stale letters, while the documented A–H test appears runnable. Require every expected master before evaluation and rebuild the blind directory atomically or remove stale contents first.

7. **Exception paths leave ComfyUI running and contaminate later launches.**  
   `scripts/music_pipeline_shard/run_ab.ps1:48-49` stops each server only on the normal path; there is no `try/finally`:
   ```powershell
   $p = Start-Comfy "0"; Run-Arms ...; Stop-Process ...
   ```
   **Failure scenario:** `Run-Arms` throws because no workflows match, or startup times out while Python is still initializing. The detached script exits but Python remains bound to 8189. Besides leaking the process, this enables the wrong-server scenario in finding 3. Server cleanup should be unconditional.

8. **The correlation guard compares sample indices without checking or reconciling sample rates and durations.**  
   `scripts/music_pipeline_shard/ab_eval.py:26-31` discards both returned sample rates and truncates to the shorter array:
   ```python
   a, _ = sf.read(...)
   b, _ = sf.read(...)
   n = min(len(a), len(b))
   return ... np.corrcoef(a[:n], b[:n])
   ```
   **Failure scenarios:**
   - An unchanged 48 kHz input returned by the fail-open path is labeled 44.1 kHz. Its waveform samples no longer align with the original, so correlation can be near zero and falsely indicate successful conversion.
   - A truncated converted output is scored only on its available prefix; there is no duration-completeness check, so an incomplete arm can pass unnoticed.

   Resample one signal to the other’s rate before correlation and reject unexpected duration mismatches. The saved round appears to use 44.1 kHz throughout, so this is primarily a guard correctness problem rather than evidence that its recorded correlations are wrong.

9. **“Mastered in-signal clicks” are actually ungated click counts.**  
   `scripts/music_pipeline_shard/ab_eval.py:53,56-59` uses `analyze(master)["clicks"]`. By contrast, `scripts/music_pipeline_shard/gated_clicks.py:15-18` processes only inputs and raw `rvc/*.flac`, never `master/*.flac`.

   Thus the report’s statement that “mastered in-signal clicks are 0–6” (`docs/research/2026-12-20-rvc-ab-round-1.md:154`) is not supported by the calculation. **Failure scenario:** mastering introduces or preserves an onset after near-silence; it is counted as a master click even though equivalent raw events are removed by the gate. This makes the raw-gated versus mastered-ungated comparison inconsistent. Run the same gate over each master and publish that value separately from the all-event count.

10. **The detached launcher reports creation failure as a successful launch.**  
    `scripts/music_pipeline_shard/launch.ps1:3-4` always prints `launched` and never throws or exits nonzero when `Win32_Process.Create` fails:
    ```powershell
    $r = Invoke-CimMethod ...
    "launched pid $($r.ProcessId) rv $($r.ReturnValue)"
    ```
    **Failure scenario:** Windows rejects the command line, returning a nonzero `ReturnValue` and PID 0; the caller still receives a success exit from PowerShell and a message beginning `launched`. The unquoted `-File $Script` also breaks script paths containing spaces. Check `ReturnValue -eq 0` and quote the script path.

## Low severity

11. **F6 does not change the RMVPE+ voicing threshold.**  
    `scripts/music_pipeline_shard/patch_rvc_fixes.py:40-45` changes only:
    ```python
    return self.model_rmvpe.infer_from_audio(...)
    ```
    The separate RMVPE+ path remains `infer_from_audio_with_pitch(..., thred=0.03)` at pinned `engines/rvc/impl/pitch_extraction.py:285`, although the new median-filter condition explicitly includes `rmvpe+`. **Failure scenario:** a fixed hybrid RMVPE+ run gets the median filter but unexpectedly retains the stock 0.03 threshold. The current S4 arm uses plain `rmvpe`, so its requested threshold is applied.

## Verified points

- The checkout is pinned at `3268e15239eb44a2a0aaeea20534459a4bfba061` (`docs/research/sources/2026-12-20-music-post-nodes/pins.txt:2`). All patch anchors match that source: `vc_infer_pipeline.py:104,199-200,292`, `loaders.py:133,205`, and `pitch_extraction.py:249,425-428`.
- With `RVC_FIXES` unset, every inserted condition takes the original path: k=1, `output_layer - 1`, f0_max 1600, no seeding, original normalization, threshold 0.03, and no added median filter. I found no stock-behaviour regression in these edits.
- F3’s inverse-square weighting already exists after the patched search, and F4’s clamp matches the saved upstream normalization logic.
- The current eight-arm filename parsing and shuffled letter-to-arm assignments are internally consistent in `ab_metrics.json` and `blind/KEY.json`; the blind risks above concern missing/stale artifacts, not the existing key permutation.
- The saved fixed timings show the conversion node uncached on its first fixed arm, so there is no evidence that S4 was served S1’s in-memory conversion cache in the recorded run.
- The `--rvc`/`--out-dir` changes in `postprocess.py:52-60,81,106-111` route the selected vocal and all outputs consistently; no arm-mixing bug was found there. `sep_setup.ps1` also checks the relevant native exit codes.
