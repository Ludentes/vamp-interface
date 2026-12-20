# Detached vocal cleaning for the A/B round. Launch via Win32_Process Create; survives the controlling PC going away.
Start-Transcript -Path C:\lab\music\logs\clean_run_transcript.log -Force | Out-Null
$ErrorActionPreference = "Continue"
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*clean_vocals.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Remove-Item C:\lab\music\sep\models\*.partial -ErrorAction SilentlyContinue
$env:PYTHONIOENCODING = "utf-8"
foreach ($l in "en", "ru") {
  Remove-Item -Recurse -Force "C:\lab\music\ab\$l\clean" -ErrorAction SilentlyContinue
  & C:\lab\music\sep\.venv\Scripts\python.exe -I C:\lab\music\scripts\clean_vocals.py "C:\lab\music\ab\$l\song.flac" "C:\lab\music\ab\$l\clean" *> "C:\lab\music\logs\clean_$l.log"
  "$l exit $LASTEXITCODE" | Out-File -Append C:\lab\music\logs\clean_status.txt
}
"CLEAN DONE" | Out-File -Append C:\lab\music\logs\clean_status.txt
Stop-Transcript | Out-Null
