# Read-only inspection template: run with  ssh shard "powershell -NoProfile -ExecutionPolicy Bypass -File C:\lab\music\scripts\ps_check.ps1"
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*clean_*' } | ForEach-Object { "$($_.ProcessId) $($_.Name) $($_.CreationDate) $($_.CommandLine.Substring(0,[Math]::Min(140,$_.CommandLine.Length)))" }
Get-Content C:\lab\music\logs\clean_status.txt -ErrorAction SilentlyContinue
