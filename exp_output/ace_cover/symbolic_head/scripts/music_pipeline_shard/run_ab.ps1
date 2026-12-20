# RVC A/B round on the isolated music ComfyUI (port 8189). Launch detached (Win32_Process Create); survives the
# controlling PC going away. Stock arms run on a stock server; *fixed arms on a server restarted with RVC_FIXES=1.
# Expects: C:\lab\music\ab\<lang>\orig_vocals.flac, ...\clean\2_dereverb\*(noreverb)*.flac, workflows in ab\wf\.
param([ValidateSet("all","stock","fixed")][string]$Only = "all")
Start-Transcript -Path C:\lab\music\logs\run_ab_transcript.log -Force | Out-Null
$ErrorActionPreference = "Stop"
$Root = "C:\lab\music"; $uv = "$Root\bin\uv.exe"; $Comfy = "$Root\ComfyUI"; $Py = "$Comfy\.venv\Scripts\python.exe"
$SepPy = "$Root\sep\.venv\Scripts\python.exe"; $Status = "$Root\logs\ab_status.txt"
function Say($m) { "$(Get-Date -Format s) $m" | Out-File -Append $Status; $m }
function Native($what) { if ($LASTEXITCODE -ne 0) { Say "FAILED ($LASTEXITCODE): $what"; throw "FAILED: $what" } }

Remove-Item $Status -ErrorAction SilentlyContinue; Say "only=$Only"
& $Py -I "$Root\scripts\patch_rvc_fixes.py" "$Comfy\custom_nodes\TTS-Audio-Suite"; Native "patch"
& $uv pip install --python $SepPy websocket-client; Native "websocket-client"
foreach ($l in "en", "ru") {
  Copy-Item "$Root\ab\$l\orig_vocals.flac" "$Comfy\input\ab_${l}_orig.flac" -Force
  $c = Get-ChildItem "$Root\ab\$l\clean\2_dereverb" -Filter "*(noreverb)*.flac" | Select-Object -First 1
  if (-not $c) { Say "FAILED: no noreverb stem for $l"; throw "no stem" }
  Copy-Item $c.FullName "$Comfy\input\ab_${l}_clean.flac" -Force
}

function Start-Comfy($fix) {
  Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*main.py*--port 8189*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
  $env:RVC_FIXES = $fix; $env:PYTHONUNBUFFERED = "1"; $env:HF_HOME = "$Root\hf-home"; $env:PYTHONIOENCODING = "utf-8"
  $ts = Get-Date -Format yyyyMMdd-HHmmss
  $p = Start-Process -FilePath $Py -ArgumentList "main.py --listen 127.0.0.1 --port 8189" -WorkingDirectory $Comfy -PassThru -WindowStyle Hidden `
       -RedirectStandardOutput "$Root\logs\comfy-ab-$ts-fix$fix.out.log" -RedirectStandardError "$Root\logs\comfy-ab-$ts-fix$fix.err.log"
  for ($i = 0; $i -lt 120; $i++) {
    Start-Sleep 2
    try { Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8189/system_stats -TimeoutSec 3 | Out-Null; Say "server up fix=$fix pid=$($p.Id)"; return $p } catch {}
  }
  Say "FAILED: server did not start (fix=$fix)"; throw "server start"
}

function Run-Arms($pattern) {
  # -like, not -Filter: -Filter ignores [] ranges
  $wfs = @(Get-ChildItem "$Root\ab\wf" -File | Where-Object { $_.Name -like $pattern })
  if ($wfs.Count -eq 0) { Say "FAILED: no workflows match $pattern"; throw "no workflows" }
  foreach ($wf in $wfs) {
    $name = $wf.BaseName  # rvc_<lang>_<input>_<setting>
    $out = "$Root\ab\out\$name"
    & $SepPy -I "$Root\scripts\run_prompt.py" --url http://127.0.0.1:8189 --workflow $wf.FullName --out $out --timeout 900
    Say "$name exit $LASTEXITCODE"
  }
}

$ErrorActionPreference = "Continue"
if ($Only -ne "fixed") { $p = Start-Comfy "0"; Run-Arms "rvc_*_S[0-2]*.json"; Stop-Process -Id $p.Id -Force }
if ($Only -ne "stock") { $p = Start-Comfy "1"; Run-Arms "rvc_*_S4fixed.json"; Stop-Process -Id $p.Id -Force }
Remove-Item Env:RVC_FIXES
Say "AB DONE"
Stop-Transcript | Out-Null
