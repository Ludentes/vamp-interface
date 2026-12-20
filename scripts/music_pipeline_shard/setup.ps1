# Isolated ComfyUI for the music post-production pipeline test on the Windows shard.
# Leaves C:\comfy\ComfyUI (the shared service install) untouched; reads its models via extra_model_paths.
# Idempotent: re-running skips finished steps. Log: C:\lab\music\logs\setup.log
$ErrorActionPreference = "Stop"
$Root = "C:\lab\music"
$env:UV_CACHE_DIR = "$Root\uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$Root\uv-python"
$env:HF_HOME = "$Root\hf-home"
New-Item -ItemType Directory -Force "$Root\bin","$Root\logs","$Root\freeze" | Out-Null
Start-Transcript -Path "$Root\logs\setup.log" -Append
function Step($name) { Write-Host "=== $(Get-Date -Format s) $name" }
# PowerShell 5.1 does not throw on a native command's nonzero exit; check every one.
function Native($what) { if ($LASTEXITCODE -ne 0) { throw "FAILED ($LASTEXITCODE): $what" } }
function Pin($dir, $ref) {
  # Make an existing or fresh checkout sit exactly on $ref, or fail.
  git -C $dir fetch --quiet --depth 1 origin $ref; Native "fetch $ref in $dir"
  git -C $dir checkout --quiet FETCH_HEAD; Native "checkout $ref in $dir"
}

$ComfyTag = "v0.49.0"
$Packs = @(
  @{ name = "ComfyUI-MelBandRoFormer"; url = "https://github.com/kijai/ComfyUI-MelBandRoFormer"; sha = "92c86854e6654f4aacc97484471af95c98ea16d4" },
  @{ name = "ComfyUI_MusicTools";      url = "https://github.com/jeankassio/ComfyUI_MusicTools"; sha = "27b4e05b128584ae83dcdf2ea8a9624c85b6db84" },
  @{ name = "TTS-Audio-Suite";         url = "https://github.com/diodiogod/TTS-Audio-Suite";    sha = "3268e15239eb44a2a0aaeea20534459a4bfba061" }
)

Step "uv"
if (-not (Test-Path "$Root\bin\uv.exe")) {
  Invoke-WebRequest "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip" -OutFile "$Root\bin\uv.zip"
  Expand-Archive "$Root\bin\uv.zip" -DestinationPath "$Root\bin" -Force
}
$uv = "$Root\bin\uv.exe"
& $uv --version

Step "ComfyUI $ComfyTag"
if (-not (Test-Path "$Root\ComfyUI\main.py")) {
  git clone --quiet --depth 1 --branch $ComfyTag https://github.com/comfyanonymous/ComfyUI "$Root\ComfyUI"; Native "clone ComfyUI"
}
if ((git -C "$Root\ComfyUI" describe --tags --exact-match 2>$null) -ne $ComfyTag) { Pin "$Root\ComfyUI" "refs/tags/$ComfyTag" }
$Py = "$Root\ComfyUI\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { & $uv venv --python 3.12 "$Root\ComfyUI\.venv"; Native "uv venv" }
$env:VIRTUAL_ENV = "$Root\ComfyUI\.venv"

Step "torch + ComfyUI requirements"
if (-not (Test-Path "$Root\freeze\0-baseline.txt")) {
  & $uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128; Native "torch install"
  & $uv pip install -r "$Root\ComfyUI\requirements.txt"; Native "ComfyUI requirements"
  $f = & $uv pip freeze; Native "pip freeze"
  $f | Out-File -Encoding ascii "$Root\freeze\0-baseline.txt"
}
# Hold the core stack fixed while installing packs.
Select-String -Path "$Root\freeze\0-baseline.txt" -Pattern '^(torch|torchvision|torchaudio|numpy|transformers|safetensors)==' |
  ForEach-Object { $_.Line } | Out-File -Encoding ascii "$Root\constraints.txt"

Step "extra_model_paths -> shared models"
@"
shared:
    base_path: C:/comfy/ComfyUI/models/
    checkpoints: checkpoints
    diffusion_models: |
        diffusion_models
        unet
    text_encoders: text_encoders
    vae: vae
"@ | Out-File -Encoding ascii "$Root\ComfyUI\extra_model_paths.yaml"

$i = 0
foreach ($p in $Packs) {
  $i++
  $dir = "$Root\ComfyUI\custom_nodes\$($p.name)"
  Step "pack $($p.name) @ $($p.sha)"
  if (-not (Test-Path $dir)) { git clone --quiet $p.url $dir; Native "clone $($p.name)" }
  if ((git -C $dir rev-parse HEAD) -ne $p.sha) { Pin $dir $p.sha }
  $frozen = "$Root\freeze\$i-$($p.name).txt"
  if (-not (Test-Path $frozen)) {
    if (Test-Path "$dir\requirements.txt") {
      & $uv pip install -r "$dir\requirements.txt" -c "$Root\constraints.txt"; Native "requirements for $($p.name)"
    }
    $f = & $uv pip freeze; Native "pip freeze"
    $f | Out-File -Encoding ascii $frozen
  }
}

Step "Mel-Band RoFormer weights (pinned revision + sha256)"
$MelDir = "$Root\ComfyUI\models\diffusion_models"
$MelFile = "$MelDir\MelBandRoformer_fp16.safetensors"
$MelSha = "6119aef379a6c7264e0b37db65ae1e6488b8ca4a00baf56d6d244737b8488226"
if ((Test-Path $MelFile) -and ((Get-FileHash -Algorithm SHA256 $MelFile).Hash.ToLower() -ne $MelSha)) {
  Write-Host "Existing MelBand file has the wrong hash; quarantining it"
  Move-Item -Force $MelFile "$MelFile.bad"
}
if (-not (Test-Path $MelFile)) {
  $tmp = "$Root\dl\melband"
  & "C:\Users\videocard\AppData\Local\Programs\Python\Python310\Scripts\hf.exe" download Kijai/MelBandRoFormer_comfy MelBandRoformer_fp16.safetensors --revision 7dc5fa7824f1f3089a5c4b130d767004ccc1ed12 --local-dir $tmp; Native "hf download MelBand"
  $got = (Get-FileHash -Algorithm SHA256 "$tmp\MelBandRoformer_fp16.safetensors").Hash.ToLower()
  if ($got -ne $MelSha) { throw "MelBand sha256 MISMATCH $got" }
  New-Item -ItemType Directory -Force $MelDir | Out-Null
  Move-Item -Force "$tmp\MelBandRoformer_fp16.safetensors" $MelFile
}
Write-Host "MelBand sha256 ok"

Step "done"
Stop-Transcript
