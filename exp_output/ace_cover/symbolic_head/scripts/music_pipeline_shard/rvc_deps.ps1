# RVC-path dependencies that TTS-Audio-Suite's requirements.txt omits (its install.py adds them).
# Hand-installed with our core stack held by constraints.txt, freeze recorded after.
$Root = "C:\lab\music"; $uv = "$Root\bin\uv.exe"
$env:UV_CACHE_DIR = "$Root\uv-cache"; $env:VIRTUAL_ENV = "$Root\ComfyUI\.venv"
$ErrorActionPreference = "Stop"
function Native($what) { if ($LASTEXITCODE -ne 0) { throw "FAILED ($LASTEXITCODE): $what" } }
Start-Transcript -Path "$Root\logs\rvc_deps.log" -Append
& $uv pip install -c "$Root\constraints.txt" librosa numba scipy pyworld praat-parselmouth torchfcpe monotonic-alignment-search resampy; Native "RVC deps"
& $uv pip install --no-deps faiss-cpu torchcrepe; Native "faiss/torchcrepe"
& "$Root\ComfyUI\.venv\Scripts\python.exe" -c "import librosa, faiss, torchcrepe, pyworld, parselmouth, torchfcpe; print('RVC imports OK', librosa.__version__, faiss.__version__)"; Native "RVC import check"
$f = & $uv pip freeze; Native "pip freeze"
$f | Out-File -Encoding ascii "$Root\freeze\4-rvc-deps.txt"
Stop-Transcript
