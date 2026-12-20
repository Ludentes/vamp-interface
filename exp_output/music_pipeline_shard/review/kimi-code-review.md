## High severity

1. **Failed installs create sentinel files, permanently skipping installation on re-run**  
   **Files:** `scripts/music_pipeline_shard/setup.ps1:37-41`, `setup.ps1:68-74`  
   `$ErrorActionPreference = "Stop"` does not make native commands such as `uv.exe` throw on a nonzero exit in PowerShell 5.1. For example, if the baseline Torch install at line 38 fails, lines 39-40 still run and create `0-baseline.txt`; subsequent runs skip both installs. Pack installation has the same problem: line 71 merely prints the failure, then line 73 writes the pack’s freeze sentinel. This leaves a silently incomplete environment that re-running setup does not repair.
   ```powershell
   if ($LASTEXITCODE -ne 0) { Write-Host "!!! requirements install FAILED ..." }
   & $uv pip freeze | Out-File ... $frozen
   ```
   **Fix:** Check `$LASTEXITCODE` immediately after every native install and throw on failure. Write each freeze/sentinel only after all associated commands succeed. Also check `pip freeze` itself before retaining its output.

2. **An interrupted prompt is reported as successful with exit code 0**  
   **File:** `scripts/music_pipeline_shard/run_prompt.py:66-83`  
   ComfyUI emits `execution_interrupted` when a prompt is cancelled, followed by the final `executing` message with `node=None`. This code ignores `execution_interrupted`; the final message then executes:
   ```python
   status = status if status != "unknown" else "success"
   ```
   A cancelled run is therefore recorded as `"status": "success"`, returns exit code 0, and may present partial outputs as a completed result.
   
   **Fix:** Handle `execution_interrupted` like a terminal failure: close the current node timing, record `"interrupted"` and the interruption details, and exit nonzero. As a defensive check, also compare the history entry’s `status.status_str` before declaring success.

3. **The documented Russian workflow generation/read path is encoding-broken on Windows PowerShell 5.1**  
   **Files:** `scripts/music_pipeline_shard/build_workflow.py:131`, `scripts/music_pipeline_shard/run_prompt.py:36`; invocation documented in `README.md:17`  
   The builder prints non-ASCII JSON with `ensure_ascii=False`, while both stdout and `Path.read_text()` use platform-default encodings. On a default Western Windows Python 3.12, redirected Russian output can raise `UnicodeEncodeError`; a UTF-8 workflow read through the ANSI locale can instead be mojibake or fail decoding. Independently, PowerShell 5.1’s `>` writes captured output as UTF-16LE, which `read_text()` does not decode correctly, commonly causing JSON parsing to fail immediately.
   
   **Fix:** Avoid shell redirection for generation: add an output-path argument and write explicitly with `encoding="utf-8"`, then read using `Path(a.workflow).read_text(encoding="utf-8-sig")`. A redirection-compatible alternative is `ensure_ascii=True` plus `Out-File -Encoding ascii`.

4. **Corrupt Mel-Band weights are accepted and never repaired by re-running setup**  
   **File:** `scripts/music_pipeline_shard/setup.ps1:81-85`  
   If `hf.exe` leaves a partial file, or an incorrect file already exists, the hash mismatch only produces `Write-Host`; setup continues to “done.” Because download is conditional only on file existence, every later run skips the download and repeats the warning while retaining the bad weights.
   
   **Fix:** Throw on hash mismatch and on nonzero `hf.exe` exit. Prefer downloading to a temporary path, verifying its hash, and atomically moving it into place. Delete or quarantine an existing mismatched file so the next run can recover.

5. **RVC dependency failures do not stop the script or reliably signal failure**  
   **File:** `scripts/music_pipeline_shard/rvc_deps.ps1:6-10`  
   Either `uv pip install` can fail, yet the script still writes `4-rvc-deps.txt` and proceeds. The final import check is also an unchecked native command, followed by `Stop-Transcript`. This can record an incomplete dependency set as the installed state and allows the known silent-RVC failure described in the README to remain unnoticed.
   
   **Fix:** Set `$ErrorActionPreference = "Stop"` for cmdlets and explicitly check `$LASTEXITCODE` after both installs, `pip freeze`, and the import command. Throw or exit nonzero immediately; only retain the freeze after installation and imports succeed.

## Medium severity

6. **Existing repositories are assumed to have the pinned revision, including after a failed checkout**  
   **File:** `scripts/music_pipeline_shard/setup.ps1:29-31`, `setup.ps1:63-66`  
   ComfyUI is skipped whenever `main.py` exists, regardless of its actual version. Each pack is skipped whenever its directory exists. If `git checkout <sha>` fails after a successful clone, the next run sees the directory and installs dependencies from whatever HEAD happens to be checked out, despite claiming to use pinned commits.
   
   **Fix:** Verify `git rev-parse HEAD` for every existing checkout. Fetch and check out the required tag/SHA when it differs, or fail loudly rather than proceeding. Only install and freeze dependencies after verifying the exact revision.

7. **`--timeout` is only a per-read idle timeout, so an active prompt can run forever**  
   **File:** `scripts/music_pipeline_shard/run_prompt.py:39`, `run_prompt.py:54-55`  
   The socket timeout is restarted for each `recv()`. A long-running or stuck execution that continues emitting progress/status messages can therefore exceed `--timeout 3600` indefinitely. A genuine receive timeout also raises an exception without writing `timings.json`.
   
   **Fix:** Compute a monotonic absolute deadline after submission and cap each receive using the remaining time. On expiry, record a timeout status and any accumulated timings, close the socket, and exit nonzero.

8. **Re-fetching the same slug is not idempotent on Windows**  
   **File:** `scripts/research/save_source.py:26`  
   After a successful first fetch, a second fetch with the same slug and content type calls:
   ```python
   tmp.rename(raw)
   ```
   with an existing destination. On Windows this raises `FileExistsError`, so the re-run fails after downloading and does not update the text, card, or log.
   
   **Fix:** Use `tmp.replace(raw)` for an atomic replacement of the completed download.

9. **PDF text extraction failures are logged as successful archives with empty or partial text**  
   **File:** `scripts/research/save_source.py:35-40`  
   `pdftotext`’s return code is ignored. For a malformed, encrypted, or otherwise unsupported PDF, it can return nonzero with empty/partial stdout; the script nevertheless writes that text and emits a card/log entry with no extraction error.
   
   **Fix:** Check `p.returncode`. Preserve the raw PDF but record a text-extraction error instead of claiming clean text; avoid overwriting previously valid extracted text with failed output.

10. **Distinct output files can overwrite each other during download**  
    **File:** `scripts/music_pipeline_shard/run_prompt.py:89-96`  
    The local destination contains only node ID and basename:
    ```python
    dest = out / f"{node_id}_{f['filename']}"
    ```
    If one node returns the same filename in two different subfolders, the second download overwrites the first, and both `files` entries point to the same local file.
    
    **Fix:** Incorporate a sanitized subfolder into the destination or detect destination collisions and add a unique suffix before writing.

The specifically mentioned normal websocket cases are handled: cached nodes are recorded by `execution_cached`, and either final `executing node=None` or `execution_success` terminates the loop. No separate correctness bug was found in `start.ps1` or in the executed workflow graph itself.
