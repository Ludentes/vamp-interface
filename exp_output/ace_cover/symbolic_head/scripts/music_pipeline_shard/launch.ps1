# Launch a script detached from the ssh session: powershell -File launch.ps1 -Script C:\lab\music\scripts\x.ps1 [-ScriptArgs "-Only stock"]
param([Parameter(Mandatory)][string]$Script, [string]$ScriptArgs = "")
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = "powershell -NoProfile -ExecutionPolicy Bypass -File $Script $ScriptArgs" }
"launched pid $($r.ProcessId) rv $($r.ReturnValue)"
