# Separate venv for python-audio-separator (vocal de-reverb / denoise before RVC). Leaves the ComfyUI venv untouched.
$ErrorActionPreference = "Stop"
function Native($what) { if ($LASTEXITCODE -ne 0) { throw "FAILED ($LASTEXITCODE): $what" } }
$Root = "C:\lab\music"; $uv = "$Root\bin\uv.exe"
$env:UV_CACHE_DIR = "$Root\uv-cache"; $env:UV_PYTHON_INSTALL_DIR = "$Root\uv-python"
Start-Transcript -Path "$Root\logs\sep_setup.log" -Append
if (-not (Test-Path "$Root\sep\.venv\Scripts\python.exe")) { & $uv venv --python 3.12 "$Root\sep\.venv"; Native "venv" }
$env:VIRTUAL_ENV = "$Root\sep\.venv"
& $uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128; Native "torch"
& $uv pip install "audio-separator[gpu]" audioread; Native "audio-separator (+audioread, undeclared dep)"
$f = & $uv pip freeze; Native "freeze"; $f | Out-File -Encoding ascii "$Root\freeze\sep-venv.txt"
& "$Root\sep\.venv\Scripts\audio-separator.exe" --env_info; Native "env_info"
& "$Root\sep\.venv\Scripts\audio-separator.exe" --list_models --list_format json | Out-File -Encoding utf8 "$Root\sep\models.json"; Native "list models"
Write-Host "SEP SETUP DONE"
Stop-Transcript
