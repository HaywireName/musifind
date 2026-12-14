# MusiFind one-time setup for Windows 10/11 (PowerShell).
# Run from the repository folder:  powershell -ExecutionPolicy Bypass -File scripts\setup-windows.ps1
# Options:  -Gpu   force the NVIDIA CUDA build of PyTorch
#           -Cpu   force the CPU-only build (default when no NVIDIA GPU is found)
param([switch]$Gpu, [switch]$Cpu)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Run($exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $exe $($argv -join ' ')" }
}
function Need($cmd, $hint) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        throw "'$cmd' was not found. Install it with:  $hint   then open a NEW PowerShell window and run this script again."
    }
}

Step "Checking required tools"
Need "py"      "winget install Python.Python.3.12"
Need "node"    "winget install OpenJS.NodeJS.LTS"
Need "npm"     "winget install OpenJS.NodeJS.LTS"
Need "git"     "winget install Git.Git"
Need "ffmpeg"  "winget install Gyan.FFmpeg"
Need "ffprobe" "winget install Gyan.FFmpeg"
& py -3.12 --version
if ($LASTEXITCODE -ne 0) { throw "Python 3.12 is required. Install it with:  winget install Python.Python.3.12" }

if (-not $Gpu -and -not $Cpu) {
    $Gpu = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
}
if ($Gpu) { Write-Host "NVIDIA GPU mode: installing the CUDA build of PyTorch." -ForegroundColor Green }
else      { Write-Host "CPU mode: no NVIDIA GPU found (or -Cpu given). Isolation will be slow." -ForegroundColor Yellow }

Step "Creating Python virtual environment in backend\.venv"
$Venv = Join-Path $Root "backend\.venv"
if (-not (Test-Path (Join-Path $Venv "Scripts\python.exe"))) { Run "py" @("-3.12", "-m", "venv", $Venv) }
$Py = Join-Path $Venv "Scripts\python.exe"
Run $Py @("-m", "pip", "install", "--upgrade", "pip")

Step "Installing PyTorch"
if ($Gpu) {
    # CUDA build of PyTorch. Current releases ship CUDA 13 builds (cu132, cu130), which need
    # an NVIDIA driver from 2025 or later (580+) and a GTX 16xx / RTX 20xx or newer card.
    # cu128 is the fallback: older PyTorch, works with 570+ drivers.
    $ok = $false
    foreach ($cu in @("cu132", "cu130", "cu128")) {
        & $Py -m pip install torch torchaudio --index-url "https://download.pytorch.org/whl/$cu"
        if ($LASTEXITCODE -eq 0) { $ok = $true; Write-Host "Installed PyTorch ($cu)." -ForegroundColor Green; break }
        Write-Host "No PyTorch $cu build for this Python; trying the next one." -ForegroundColor Yellow
    }
    if (-not $ok) { throw "Could not install a CUDA build of PyTorch. Re-run with -Cpu, or see https://pytorch.org/get-started/locally/" }
} else {
    Run $Py @("-m", "pip", "install", "torch", "torchaudio")
}

Step "Installing backend and processing packages"
Run $Py @("-m", "pip", "install", "-r", (Join-Path $Root "backend\requirements.txt"))
$SepReq = Join-Path $Root "packages\musifind_separation\requirements.txt"
if ($Gpu) { $SepReq = Join-Path $Root "packages\musifind_separation\requirements-gpu.txt" }
Run $Py @("-m", "pip", "install", "-r", $SepReq)
Run $Py @("-m", "pip", "install", "-r", (Join-Path $Root "packages\requirements-transcribe.txt"))
# basic-pitch pins TensorFlow (no Python 3.12 wheel); it runs on its bundled ONNX model instead.
Run $Py @("-m", "pip", "install", "--no-deps", "basic-pitch==0.4.0")

Step "Checking which device isolation will use"
Push-Location (Join-Path $Root "packages")
try {
    & $Py -m musifind_separation.benchmark --check
    if ($Gpu -and $LASTEXITCODE -ne 0) { Write-Host "The GPU is NOT being used. See the PROBLEM line above." -ForegroundColor Red }
} finally { Pop-Location }

Step "Building the web page"
Push-Location (Join-Path $Root "frontend")
try {
    Run "npm" @("ci")
    Run "npm" @("run", "build")
} finally { Pop-Location }

Write-Host "`nSetup finished. Start MusiFind with:  powershell -ExecutionPolicy Bypass -File scripts\run-windows.ps1" -ForegroundColor Green
