# MusiFind one-time setup for Windows 10/11 (PowerShell).
# Run from the repository folder:  powershell -ExecutionPolicy Bypass -File scripts\setup-windows.ps1
# Options:  -Gpu   force the NVIDIA CUDA build of PyTorch
#           -Amd   force AMD's ROCm build of PyTorch (Windows 11, Radeon RX 7000 / 9000 series)
#           -DirectML  any DirectX 12 GPU (e.g. Radeon RX 6000, Intel Arc) through ONNX Runtime's
#                      DirectML provider (onnxruntime-directml); picked automatically for Radeons
#                      that ROCm does not support and for Intel Arc
#           -Cpu   force the CPU-only build (default when no supported GPU is found)
#           -RepairOnnxRuntime  only redo the last step of a DirectML install (onnxruntime-directml);
#                      start-windows.ps1 and benchmark-windows.ps1 call this when it was replaced
param([switch]$Gpu, [switch]$Amd, [switch]$DirectML, [switch]$Cpu, [switch]$RepairOnnxRuntime)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Run($exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $exe $($argv -join ' ')" }
}
# Runs Python and returns what it printed; errors are hidden (they only mean "no").
# EAP "Continue" here: Windows PowerShell 5.1 turns redirected stderr into a fatal error under "Stop".
function PyOut($py, [string]$code) {
    $ErrorActionPreference = "Continue"
    $out = & $py -c $code 2>$null
    return (($out | Out-String).Trim())
}

# DirectML: onnxruntime-directml provides the same "onnxruntime" module as plain onnxruntime, which
# audio-separator and Basic Pitch pull in. Two packages owning one module break each other, so it
# goes in LAST, after every other pip install. Its CPU provider still serves Basic Pitch.
$OrtDml = "onnxruntime-directml==1.24.4"
$DmlCheck = "import onnxruntime as o; print('DmlExecutionProvider' in o.get_available_providers())"
$HasDist = "import importlib.metadata as m; print(any((d.metadata['Name'] or '').lower() == '{0}' for d in m.distributions()))"
function Install-OrtDml($py) {
    Run $py @("-m", "pip", "uninstall", "-y", "onnxruntime", "onnxruntime-directml")
    Run $py @("-m", "pip", "install", $OrtDml)
    if ((PyOut $py $DmlCheck) -ne "True") {
        throw ("onnxruntime-directml was installed, but ONNX Runtime does not offer DirectML. " +
               "Update the graphics driver (DirectX 12 is needed), then run setup again, or use -Cpu.")
    }
    Write-Host "ONNX Runtime with DirectML is installed." -ForegroundColor Green
}

if ($RepairOnnxRuntime) {
    $Py = Join-Path $Root "backend\.venv\Scripts\python.exe"
    if (-not (Test-Path $Py)) { throw "MusiFind is not set up yet: $Py is missing." }
    Step "Reinstalling ONNX Runtime with DirectML (a later install had replaced it)"
    Install-OrtDml $Py
    exit 0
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

# AMD's PyTorch for Windows (ROCm 7.2.1). Supported cards, per AMD's compatibility matrix:
# RX 9070 / 9070 XT / 9060 XT, AI PRO R9700, RX 7900 XTX, PRO W7900, RX 7700 (other
# RDNA3/RDNA4 cards may work but are not on AMD's list). Needs Windows 11, Python 3.12 and
# AMD Software: Adrenalin 26.2.2 or newer.
$RocmBase = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"
$RocmSdk = @("rocm_sdk_core-7.2.1-py3-none-win_amd64.whl", "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
             "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl", "rocm-7.2.1.tar.gz")
$RocmTorch = @("torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl", "torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
               "torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl")
$RocmCards = 'RX 9070|RX 9060|R9700|RX 7900|W7900|RX 7800|RX 7700'
$IsWin11 = [Environment]::OSVersion.Version.Build -ge 22000

# No NVIDIA card and no ROCm-supported Radeon: any other DirectX 12 GPU (Radeon RX 6000 and older
# RDNA, other RX 7000, Intel Arc) runs isolation through ONNX Runtime's DirectML provider.
if (-not $Gpu -and -not $Amd -and -not $DirectML -and -not $Cpu) {
    $Gpu = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
    if (-not $Gpu) {
        $cards = (Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }) -join "; "
        if ($cards -match 'Radeon') {
            Write-Host "AMD graphics found: $cards" -ForegroundColor Cyan
            if (($cards -match $RocmCards) -and $IsWin11) { $Amd = $true }
            else {
                $DirectML = $true
                Write-Host ("This Radeon is not supported by AMD's ROCm for Windows (RX 7000 / 9000 series on " +
                            "Windows 11), so it will be used through DirectML (ONNX Runtime). If that fails, " +
                            "isolation falls back to the CPU by itself.") -ForegroundColor Yellow
            }
        } elseif ($cards -match 'Intel.*\bArc\b') {
            Write-Host "Intel Arc graphics found: $cards. It will be used through DirectML (ONNX Runtime)." -ForegroundColor Cyan
            $DirectML = $true
        }
    }
}
if ($Amd -and [Environment]::OSVersion.Version.Build -lt 22000) {
    throw "AMD's PyTorch for Windows needs Windows 11. Re-run with -DirectML or -Cpu."
}
if ($Gpu)     { Write-Host "NVIDIA GPU mode: installing the CUDA build of PyTorch." -ForegroundColor Green }
elseif ($Amd) { Write-Host "AMD GPU mode: installing AMD's ROCm build of PyTorch (needs Adrenalin driver 26.2.2+)." -ForegroundColor Green }
elseif ($DirectML) { Write-Host "DirectML mode: installing PyTorch (CPU) plus ONNX Runtime with DirectML for the GPU." -ForegroundColor Green }
else          { Write-Host "CPU mode: no supported GPU found (or -Cpu given). Isolation will be slow." -ForegroundColor Yellow }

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
} elseif ($Amd) {
    # ROCm runtime first, then PyTorch built for it (AMD's own wheels, Python 3.12 only).
    Run $Py (@("-m", "pip", "install", "--no-cache-dir") + ($RocmSdk | ForEach-Object { "$RocmBase/$_" }))
    Run $Py (@("-m", "pip", "install", "--no-cache-dir") + ($RocmTorch | ForEach-Object { "$RocmBase/$_" }))
} else {
    # CPU and DirectML: PyPI's PyTorch for Windows (CPU-only; with DirectML the GPU work is done by
    # ONNX Runtime). ">=2.5" also upgrades the PyTorch 2.4.1 that the old torch-directml mode installed.
    if ((PyOut $Py ($HasDist -f "torch-directml")) -eq "True") {
        Write-Host "Removing torch-directml (no longer used)." -ForegroundColor Yellow
        Run $Py @("-m", "pip", "uninstall", "-y", "torch-directml")
    }
    Run $Py @("-m", "pip", "install", "torch>=2.5", "torchaudio>=2.5")
}

# Keep the PyTorch build installed above: later requirements must not swap it for PyPI's CPU build.
$Cons = Join-Path $env:TEMP "musifind-torch-constraints.txt"
(& $Py -m pip freeze) | Where-Object { $_ -match '^(torch|torchaudio|torchvision)==' } | Set-Content $Cons

Step "Installing backend and processing packages"
Run $Py @("-m", "pip", "install", "-c", $Cons, "-r", (Join-Path $Root "backend\requirements.txt"))
$SepReq = Join-Path $Root "packages\musifind_separation\requirements.txt"
if ($Gpu) { $SepReq = Join-Path $Root "packages\musifind_separation\requirements-gpu.txt" }
if ($DirectML) { $SepReq = Join-Path $Root "packages\musifind_separation\requirements-directml.txt" }
Run $Py @("-m", "pip", "install", "-c", $Cons, "-r", $SepReq)
Run $Py @("-m", "pip", "install", "-c", $Cons, "-r", (Join-Path $Root "packages\requirements-transcribe.txt"))
# basic-pitch pins TensorFlow (no Python 3.12 wheel); it runs on its bundled ONNX model instead.
Run $Py @("-m", "pip", "install", "--no-deps", "basic-pitch==0.4.0")

# Marker read by start-windows.ps1 and benchmark-windows.ps1: "check that DirectML is still there".
$DmlMarker = Join-Path $Venv "musifind-directml.txt"
if ($DirectML) {
    Step "Installing ONNX Runtime with DirectML (last, so nothing replaces it)"
    Install-OrtDml $Py
    Set-Content -Path $DmlMarker -Value $OrtDml -Encoding ASCII
} else {
    if (Test-Path $DmlMarker) { Remove-Item $DmlMarker -Force }
    if ((PyOut $Py ($HasDist -f "onnxruntime-directml")) -eq "True") {
        # Leaving DirectML mode: put plain onnxruntime back (both packages own the same files).
        Step "Replacing onnxruntime-directml with the normal onnxruntime"
        Run $Py @("-m", "pip", "uninstall", "-y", "onnxruntime-directml", "onnxruntime")
        Run $Py @("-m", "pip", "install", "-c", $Cons, "onnxruntime")
    }
}

Step "Checking which device isolation will use"
Push-Location (Join-Path $Root "packages")
try {
    & $Py -m musifind_separation.benchmark --check
    if (($Gpu -or $Amd -or $DirectML) -and $LASTEXITCODE -ne 0) { Write-Host "The GPU is NOT being used. See the PROBLEM line above." -ForegroundColor Red }
} finally { Pop-Location }

Step "Building the web page"
Push-Location (Join-Path $Root "frontend")
try {
    Run "npm" @("ci")
    Run "npm" @("run", "build")
} finally { Pop-Location }

Write-Host "`nSetup finished. Start MusiFind by double-clicking  Start MusiFind.bat  in the MusiFind folder." -ForegroundColor Green
