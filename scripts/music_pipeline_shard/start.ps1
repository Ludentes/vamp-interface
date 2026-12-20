# Start the isolated music-test ComfyUI on 127.0.0.1:8189 (reach it via: ssh -L 8189:127.0.0.1:8189 shard).
# Launch detached:  Invoke-CimMethod Win32_Process Create "powershell -NoProfile -ExecutionPolicy Bypass -File C:\lab\music\scripts\start.ps1"
$Root = "C:\lab\music"
$env:HF_HOME = "$Root\hf-home"
$env:PYTHONIOENCODING = "utf-8"
Set-Location "$Root\ComfyUI"
& "$Root\ComfyUI\.venv\Scripts\python.exe" main.py --listen 127.0.0.1 --port 8189 *> "$Root\logs\comfy-$(Get-Date -Format yyyyMMdd-HHmmss).log"
