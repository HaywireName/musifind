# Measures how fast MusiFind separates a song on this computer's graphics card, compared with the CPU.
# Double-click "Benchmark GPU.bat" in the main folder instead of running this file directly.
# Or, from the repository folder:  powershell -ExecutionPolicy Bypass -File scripts\benchmark-windows.ps1
#
# What it does:
#   1. Checks which device separation will use (python -m musifind_separation.benchmark --check).
#   2. Lets you pick a song in a normal Windows "Open" window.
#   3. Times the separation on the GPU and on the CPU (--compare-cpu) and prints a SUMMARY.
#   4. Saves everything in the "benchmark-results" folder: a .json report and a .txt copy of the
#      text in this window. Send both files back.
# Options:  -Song "C:\path\song.mp3"   skip the Open window
#           -Seconds 60               only use the first 60 seconds of the song (quicker)
param([string]$Song = "", [double]$Seconds = 0)
# "Continue": Windows PowerShell 5.1 turns any text a program writes to its error stream into a
# fatal error under "Stop". Python's log messages go there, so failures are checked by exit code.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Host.UI.RawUI.WindowTitle = "MusiFind GPU benchmark"

function Say($msg)  { Write-Host $msg }
function Good($msg) { Write-Host "  OK   $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "  !    $msg" -ForegroundColor Yellow }
function Step($msg) { Write-Host "`n$msg" -ForegroundColor Cyan }
function Stop-WithProblem([string]$what, [string[]]$fix) {
    Write-Host ""
    Write-Host "  The benchmark could not run: $what" -ForegroundColor Red
    foreach ($line in $fix) { Write-Host "    $line" }
    Write-Host ""
    exit 1
}

Say ""
Say "  MusiFind GPU benchmark"
Say "  ----------------------"
Say "  Folder: $Root"

# ---------------------------------------------------------------- environment
# Same virtual environment and settings as scripts\start-windows.ps1 (using the venv's own
# python.exe is what "activating" it does; VIRTUAL_ENV and PATH are set too).
$Venv = Join-Path $Root "backend\.venv"
$Py   = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Stop-WithProblem "MusiFind is not set up on this computer yet." @(
        "Double-click 'Start MusiFind.bat' first and let it finish setting up,",
        "then close it and double-click 'Benchmark GPU.bat' again.")
}
$env:VIRTUAL_ENV = $Venv
$env:Path = (Join-Path $Venv "Scripts") + ";" + $env:Path
$Packages = Join-Path $Root "packages"
$env:PYTHONPATH = $Packages
$env:MUSIFIND_PIPELINE_PATH = $Packages
# Reuse the model files the app downloaded (about 700 MB the first time if it never ran).
if (-not $env:MUSIFIND_MODEL_DIR) { $env:MUSIFIND_MODEL_DIR = Join-Path $Root "models" }
# Python output must reach this window line by line, and song names with accents must not crash it.
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false) } catch { }

# ---------------------------------------------------------------- results folder and log
$OutDir = Join-Path $Root "benchmark-results"
if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Path $OutDir | Out-Null }
$stamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$Json = Join-Path $OutDir "benchmark-$stamp.json"
$Log  = Join-Path $OutDir "benchmark-$stamp.txt"
Set-Content -Path $Log -Value "MusiFind GPU benchmark $stamp" -Encoding UTF8

# Runs Python, shows its output here and also appends it to the log. Returns the output lines.
function Invoke-Logged([string[]]$argv) {
    $lines = New-Object System.Collections.Generic.List[string]
    & $Py @argv 2>&1 | ForEach-Object {
        $line = "$_"
        Write-Host $line
        Add-Content -Path $Log -Value $line -Encoding UTF8
        $lines.Add($line)
    }
    $script:PyExit = $LASTEXITCODE
    return ,$lines
}

# ---------------------------------------------------------------- 1. device check
Step "Step 1 of 3: checking which device separation will use"
# DirectML machines: onnxruntime-directml must be the installed ONNX Runtime (see setup-windows.ps1).
$DmlMarker = Join-Path $Venv "musifind-directml.txt"
if (Test-Path $DmlMarker) {
    $dmlOk = (& $Py -c "import onnxruntime as o; print('DmlExecutionProvider' in o.get_available_providers())" 2>$null | Out-String).Trim()
    if ($dmlOk -ne "True") {
        Warn "The graphics card runtime (onnxruntime-directml) was replaced by another install. Repairing it."
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "scripts\setup-windows.ps1") -RepairOnnxRuntime
        if ($LASTEXITCODE -eq 0) { Good "Graphics card runtime repaired." }
        else { Warn "The repair failed; the benchmark will show the CPU only." }
    }
}
Push-Location $Packages
try {
    $null = Invoke-Logged @("-m", "musifind_separation.benchmark", "--check")
} finally { Pop-Location }
if ($script:PyExit -ne 0) {
    Warn "The check above reports a PROBLEM, so the graphics card may not be used. Continuing anyway;"
    Say  "       the results show what happens. Send them back together with this window's text."
}

# ---------------------------------------------------------------- 2. pick a song
Step "Step 2 of 3: choose a song"
if (-not $Song) {
    Say "  A window opens to choose a song (it may be behind this one; look in the taskbar)."
    Add-Type -AssemblyName System.Windows.Forms
    $owner = New-Object System.Windows.Forms.Form
    $owner.TopMost = $true
    $dlg = New-Object System.Windows.Forms.OpenFileDialog
    $dlg.Title = "Choose a song for the MusiFind GPU benchmark"
    $dlg.Filter = "Audio files (*.mp3;*.wav;*.flac;*.m4a;*.aac;*.ogg;*.opus;*.wma;*.aif;*.aiff)|*.mp3;*.wav;*.flac;*.m4a;*.aac;*.ogg;*.opus;*.wma;*.aif;*.aiff|All files (*.*)|*.*"
    $dlg.Multiselect = $false
    $music = [Environment]::GetFolderPath("MyMusic")
    if ($music -and (Test-Path $music)) { $dlg.InitialDirectory = $music }
    $picked = $dlg.ShowDialog($owner)
    $owner.Dispose()
    if ($picked -ne [System.Windows.Forms.DialogResult]::OK) {
        Stop-WithProblem "no song was chosen." @("Double-click 'Benchmark GPU.bat' again and pick a song.")
    }
    $Song = $dlg.FileName
}
if (-not (Test-Path -LiteralPath $Song)) { Stop-WithProblem "the song was not found: $Song" @() }
Good "Song: $Song"

# ---------------------------------------------------------------- 3. benchmark
Step "Step 3 of 3: timing the separation on the graphics card and on the CPU"
Say "  This takes about 10 to 20 minutes: the graphics card runs are quick, the two CPU runs are slow."
Say "  Please leave this window open. (Add -Seconds 60 after the .bat name to use only 1 minute of the song.)"
Say "  The very first time it also prepares the model for the graphics card (about a minute) and"
Say "  checks its accuracy (under a minute). That is done once and reused afterwards."
Say "  Songs longer than 5 minutes are cut to their first 2 minutes."
Say ""
$benchArgs = @("-m", "musifind_separation.benchmark", $Song, "--compare-cpu", "--out", $Json)
if ($Seconds -gt 0) { $benchArgs += @("--seconds", $Seconds.ToString([Globalization.CultureInfo]::InvariantCulture)) }
$started = Get-Date
Push-Location $Packages
try {
    $out = Invoke-Logged $benchArgs
} finally { Pop-Location }
$minutes = [math]::Round(((Get-Date) - $started).TotalMinutes, 1)

# The SUMMARY block is printed last by the benchmark; show it again where it cannot be missed.
$summary = New-Object System.Collections.Generic.List[string]
$inSummary = $false
foreach ($line in $out) {
    if ($line.Trim() -eq "SUMMARY") { $inSummary = $true; continue }
    if ($inSummary) {
        if ($line.StartsWith("  ")) { $summary.Add($line.Trim()) } else { $inSummary = $false }
    }
}

Write-Host ""
Write-Host "  ============================================================" -ForegroundColor Green
if ($script:PyExit -eq 0 -and $summary.Count -gt 0) {
    Write-Host "   RESULT" -ForegroundColor Green
    Write-Host "  ============================================================" -ForegroundColor Green
    foreach ($line in $summary) { Write-Host "   $line" -ForegroundColor White }
} else {
    Write-Host "   The benchmark did not finish (exit code $($script:PyExit))." -ForegroundColor Red
    Write-Host "  ============================================================" -ForegroundColor Green
    Write-Host "   The messages above say why."
}
Write-Host ""
Say "  Took $minutes minutes in total."
Say "  Results saved in the folder:  $OutDir"
if (Test-Path $Json) { Say "    $(Split-Path -Leaf $Json)   (the measurements)" }
Say "    $(Split-Path -Leaf $Log)   (the text of this window)"
Write-Host "  Please send both files back." -ForegroundColor Yellow
Add-Content -Path $Log -Value @("", "Took $minutes minutes in total.") -Encoding UTF8
# Open the folder so the files are easy to find and attach.
try { Start-Process explorer.exe -ArgumentList "`"$OutDir`"" } catch { }
if ($script:PyExit -ne 0) { exit 1 }
exit 0
