# MusiFind launcher for Windows. Double-click "Start MusiFind.bat" in the main folder instead of
# running this file directly; the .bat file takes care of PowerShell's script permissions.
#
# What it does, in order:
#   1. Checks that Python 3.12, Node.js, FFmpeg and Git are installed (offers to install them).
#   2. Downloads the newest version of MusiFind from GitHub if there is one (asks first).
#   3. Runs the one-time setup when it is needed: the first time, or when an update changed
#      what MusiFind needs. Otherwise it skips straight to starting.
#   4. Starts MusiFind and opens it in your browser once it is ready.
#
# Options (add them after the .bat name in a terminal, e.g.  "Start MusiFind.bat" -NoUpdate):
#   -NoUpdate    do not look for updates
#   -Update      download updates without asking
#   -Setup       run the setup again even if nothing changed (fixes a broken install)
#   -Cpu / -Gpu / -Amd / -DirectML   choose how isolation runs; passed to setup-windows.ps1
#                                    and remembered for later runs (-DirectML: Radeon RX 6000,
#                                    Intel Arc and other DirectX 12 GPUs, through ONNX Runtime)
#   -Port 8001   use another port (default 8000)
param(
    [int]$Port = 8000,
    [switch]$NoUpdate,
    [switch]$Update,
    [switch]$Setup,
    [switch]$Cpu, [switch]$Gpu, [switch]$Amd, [switch]$DirectML
)
# "Continue": Windows PowerShell 5.1 turns any text a program writes to its error stream into
# a fatal error under "Stop", even with 2>$null. Failures are checked by exit code instead.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Host.UI.RawUI.WindowTitle = "MusiFind"

# ---------------------------------------------------------------- helpers
function Say($msg)  { Write-Host $msg }
function Good($msg) { Write-Host "  OK   $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "  !    $msg" -ForegroundColor Yellow }
function Step($msg) { Write-Host "`n$msg" -ForegroundColor Cyan }

# A problem we can explain in plain words. The .bat file keeps the window open afterwards.
function Stop-WithProblem([string]$what, [string[]]$fix) {
    Write-Host ""
    Write-Host "  ============================================================" -ForegroundColor Red
    Write-Host "   MusiFind could not start" -ForegroundColor Red
    Write-Host "  ============================================================" -ForegroundColor Red
    Write-Host ""
    Write-Host "  What went wrong:" -ForegroundColor Red
    Write-Host "    $what"
    if ($fix) {
        Write-Host ""
        Write-Host "  How to fix it:" -ForegroundColor Yellow
        foreach ($line in $fix) { Write-Host "    $line" }
    }
    Write-Host ""
    exit 1
}

function Ask-YesNo([string]$question, [bool]$default = $true) {
    $hint = if ($default) { "[Y/n]" } else { "[y/N]" }
    $answer = Read-Host "  $question $hint"
    if ([string]::IsNullOrWhiteSpace($answer)) { return $default }
    return $answer.Trim().ToLower().StartsWith("y")
}

function Has($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }

# After winget installs something, this window does not see it until PATH is re-read.
function Refresh-Path {
    $machine = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $user    = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$machine;$user"
}

# Checks one tool; offers to install it with winget when it is missing.
function Require-Tool([string]$name, [scriptblock]$isInstalled, [string]$wingetId, [string]$manualUrl) {
    if (& $isInstalled) { Good "$name found"; return }
    Warn "$name is not installed (MusiFind needs it)."
    if (Has "winget") {
        if (Ask-YesNo "Install $name now? It takes a minute or two.") {
            & winget install --id $wingetId -e --accept-package-agreements --accept-source-agreements
            Refresh-Path
            if (& $isInstalled) { Good "$name installed"; return }
            Stop-WithProblem "$name was installed, but this window cannot see it yet." @(
                "Close this window and double-click 'Start MusiFind' again.",
                "If it still says this, restart the computer once.")
        }
    }
    Stop-WithProblem "$name is not installed." @(
        "Open PowerShell (Start menu, type PowerShell) and run:",
        "    winget install --id $wingetId -e",
        "or download it from $manualUrl",
        "Then close this window and double-click 'Start MusiFind' again.")
}

# SHA-256 over the content of a list of files, so we can tell when any of them changed.
function Get-FilesHash([string[]]$files) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $all = New-Object System.Collections.Generic.List[byte]
    foreach ($f in ($files | Sort-Object)) {
        $rel = $f.Substring($Root.Length)
        $all.AddRange([System.Text.Encoding]::UTF8.GetBytes($rel))
        if (Test-Path $f) {
            # Ignore Windows/Unix line ending differences, which git may change.
            $text = [System.IO.File]::ReadAllText($f) -replace "`r`n", "`n"
            $all.AddRange([System.Text.Encoding]::UTF8.GetBytes($text))
        }
    }
    return ([BitConverter]::ToString($sha.ComputeHash($all.ToArray()))) -replace "-", ""
}

function Test-Port([int]$p) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $task = $client.ConnectAsync("127.0.0.1", $p)
        return ($task.Wait(500) -and $client.Connected)
    } catch { return $false } finally { $client.Close() }
}

# True when a MusiFind server answers on this port. Talks to it directly, never via a proxy.
$HealthCheck = {
    param([string]$u)
    try {
        $req = [System.Net.HttpWebRequest]::Create("$u/api/health")
        $req.Proxy = $null
        $req.Timeout = 3000
        $resp = $req.GetResponse()
        try { $body = (New-Object System.IO.StreamReader($resp.GetResponseStream())).ReadToEnd() }
        finally { $resp.Close() }
        return ($body -match '"services"')
    } catch { return $false }
}
function Test-MusiFind([int]$p) { return (& $HealthCheck "http://127.0.0.1:$p") }

# Anything unexpected still ends with a readable message instead of a wall of red text.
trap {
    Stop-WithProblem "Unexpected error: $($_.Exception.Message)" @(
        "Copy the text of this window and send it for help.",
        "Running the launcher again with -Setup fixes most broken installations.")
}

Say ""
Say "  MusiFind"
Say "  --------"
Say "  Folder: $Root"

# ---------------------------------------------------------------- 1. tools
Step "Step 1 of 4: checking the programs MusiFind needs"
Require-Tool "Python 3.12" { (Has "py") -and ((& py -3.12 -c "print(1)" 2>$null) -eq "1") } `
    "Python.Python.3.12" "https://www.python.org/downloads/ (pick 3.12, tick 'Add to PATH')"
Require-Tool "Node.js" { (Has "node") -and (Has "npm") } "OpenJS.NodeJS.LTS" "https://nodejs.org/ (LTS version)"
Require-Tool "FFmpeg" { (Has "ffmpeg") -and (Has "ffprobe") } "Gyan.FFmpeg" "https://www.gyan.dev/ffmpeg/builds/"
Require-Tool "Git" { Has "git" } "Git.Git" "https://git-scm.com/download/win"

# ---------------------------------------------------------------- 2. updates
Step "Step 2 of 4: looking for a newer version"
$isRepo = Test-Path (Join-Path $Root ".git")
if ($NoUpdate) {
    Say "  Skipped (-NoUpdate)."
} elseif (-not $isRepo) {
    Warn "This folder was not downloaded with git, so it cannot update itself."
    Say  "       To get updates, download MusiFind again with:"
    Say  "       git clone https://github.com/HaywireName/musifind.git"
} else {
    $branch = (& git rev-parse --abbrev-ref HEAD 2>$null)
    & git fetch --quiet origin 2>$null
    if ($LASTEXITCODE -ne 0) {
        Warn "Could not reach GitHub (no internet?). Starting the version you have."
    } else {
        # The normal version of MusiFind is the "main" branch. A copy on another branch (for
        # example an old work branch that was the default when it was cloned) never gets updates.
        & git rev-parse --verify --quiet origin/main 2>$null | Out-Null
        $hasMain = ($LASTEXITCODE -eq 0)
        if ($hasMain -and $branch -ne "main") {
            $shown = if ($branch -eq "HEAD") { "a fixed older version" } else { "the branch '$branch'" }
            Warn "This copy is on $shown, not on the normal version ('main'), so it misses updates."
            if ($Update -or (Ask-YesNo "Switch to the normal version now? (recommended)")) {
                & git checkout --quiet main
                if ($LASTEXITCODE -ne 0) {
                    Warn "Could not switch, usually because files in this folder were edited."
                    Say  "       To see what was changed, run:  git status"
                    Say  "       To keep your edits aside and switch anyway, run:  git stash   then   git checkout main"
                } else {
                    Good "Switched to the normal version. Restarting the launcher."
                    $pass = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $Root "scripts\start-windows.ps1"), "-Port", $Port)
                    foreach ($s in "Update", "Setup", "Cpu", "Gpu", "Amd", "DirectML") {
                        if ((Get-Variable $s -ValueOnly).IsPresent) { $pass += "-$s" }
                    }
                    & powershell.exe @pass
                    exit $LASTEXITCODE
                }
            }
            $branch = (& git rev-parse --abbrev-ref HEAD 2>$null)
        }
        $upstream = (& git rev-parse --abbrev-ref --symbolic-full-name "@{u}" 2>$null)
        if ($branch -eq "HEAD") {
            Warn "This folder is set to one fixed older version, so it cannot update."
            Say  "       To go back to the normal version, run in this folder:  git checkout main"
        } elseif (-not $upstream) {
            Warn "You are on branch '$branch', which does not follow a branch on GitHub."
            Say  "       To go back to the normal version, run in this folder:  git checkout main"
        } else {
            $behind = [int](& git rev-list --count "HEAD..$upstream")
            if ($behind -eq 0) {
                Good "You have the newest version ($branch)."
            } else {
                Say "  A newer version of MusiFind is available ($behind change(s) on $upstream)."
                if ($Update -or (Ask-YesNo "Download it now?")) {
                    $before = (& git rev-parse HEAD:scripts/start-windows.ps1 2>$null)
                    & git pull --ff-only --quiet
                    if ($LASTEXITCODE -ne 0) {
                        Warn "The update could not be applied, usually because files in this folder were edited."
                        Say  "       Starting the version you have. To see what was changed, run:  git status"
                        Say  "       To throw away your own edits and update (careful), run:"
                        Say  "         git stash   then   git pull"
                    } else {
                        Good "Updated."
                        # If the update changed this launcher, run the new launcher instead.
                        $after = (& git rev-parse HEAD:scripts/start-windows.ps1 2>$null)
                        if ($before -ne $after) {
                            Say "  The launcher itself was updated; restarting it."
                            $pass = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $PSCommandPath, "-NoUpdate", "-Port", $Port)
                            foreach ($s in "Setup", "Cpu", "Gpu", "Amd", "DirectML") {
                                if ((Get-Variable $s -ValueOnly).IsPresent) { $pass += "-$s" }
                            }
                            & powershell.exe @pass
                            exit $LASTEXITCODE
                        }
                    }
                } else {
                    Say "  Keeping the version you have."
                }
            }
        }
    }
}

# ---------------------------------------------------------------- 3. setup
Step "Step 3 of 4: checking the installation"
$Venv  = Join-Path $Root "backend\.venv"
$Py    = Join-Path $Venv "Scripts\python.exe"
$Stamp = Join-Path $Venv "musifind-setup.txt"
$Dist  = Join-Path $Root "frontend\dist"
$DistStamp = Join-Path $Dist "musifind-build.txt"

# Everything that decides what setup installs. Any change here means setup runs again.
$setupFiles = @(
    (Join-Path $Root "scripts\setup-windows.ps1"),
    (Join-Path $Root "backend\requirements.txt"),
    (Join-Path $Root "packages\requirements-transcribe.txt")
) + @(Get-ChildItem (Join-Path $Root "packages") -Recurse -Filter "requirements*.txt" -ErrorAction SilentlyContinue |
      ForEach-Object { $_.FullName })
$setupFiles = $setupFiles | Select-Object -Unique
$setupHash = Get-FilesHash $setupFiles

# The setup mode (GPU / CPU ...) is remembered so automatic re-runs install the same thing.
$mode = ""
foreach ($s in "Cpu", "Gpu", "Amd", "DirectML") { if ((Get-Variable $s -ValueOnly).IsPresent) { $mode = $s } }
$old = @{}
if (Test-Path $Stamp) {
    foreach ($line in Get-Content $Stamp) { if ($line -match '^(\w+)=(.*)$') { $old[$matches[1]] = $matches[2] } }
}
if (-not $mode -and $old["mode"]) { $mode = $old["mode"] }

$reason = $null
if (-not (Test-Path $Py))                   { $reason = "MusiFind has not been set up on this computer yet." }
elseif ($Setup)                             { $reason = "You asked for setup to run again (-Setup)." }
elseif (-not (Test-Path $Stamp))            { $reason = "This installation was made before the launcher existed; checking it once." }
elseif ($old["hash"] -ne $setupHash)        { $reason = "The update changed what MusiFind needs." }
elseif ($mode -ne $old["mode"])             { $reason = "You chose a different mode (-$mode)." }

if ($reason) {
    Say "  $reason"
    Say "  Running setup now. The first time takes 10 to 20 minutes and downloads a few GB."
    Say "  Later runs only install what changed. Please leave this window open."
    $setupArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $Root "scripts\setup-windows.ps1"))
    if ($mode) { $setupArgs += "-$mode" }
    & powershell.exe @setupArgs
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Py)) {
        Stop-WithProblem "Setup did not finish. The red message above this box says which step failed." @(
            "Fix that problem (often: no internet, or a program from step 1 is missing),",
            "then double-click 'Start MusiFind' again. Setup continues where it stopped.",
            "If it keeps failing, copy the text of this window and send it for help.")
    }
    Set-Content -Path $Stamp -Value @("hash=$setupHash", "mode=$mode", "date=$(Get-Date -Format s)") -Encoding ASCII
    # setup-windows.ps1 also builds the web page.
    $built = $true
    Good "Setup finished."
} else {
    Good "Installation is up to date."
    $built = $false
}

# DirectML machines (setup leaves this marker): onnxruntime-directml must stay the installed ONNX
# Runtime. Any later pip install that pulls plain onnxruntime replaces it without a word, and the
# GPU would go unused. The check takes about a second; the repair only redoes that one package.
$DmlMarker = Join-Path $Venv "musifind-directml.txt"
if ((Test-Path $DmlMarker) -and (Test-Path $Py)) {
    $dmlOk = (& $Py -c "import onnxruntime as o; print('DmlExecutionProvider' in o.get_available_providers())" 2>$null | Out-String).Trim()
    if ($dmlOk -eq "True") {
        Good "Graphics card runtime (ONNX Runtime with DirectML) is ready."
    } else {
        Warn "The graphics card runtime (onnxruntime-directml) was replaced by another install. Repairing it."
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "scripts\setup-windows.ps1") -RepairOnnxRuntime
        if ($LASTEXITCODE -eq 0) { Good "Graphics card runtime repaired." }
        else { Warn "The repair failed, so isolation uses the CPU for now. Run the launcher with -Setup to fix it." }
    }
}

# The web page is rebuilt (about a minute) whenever its source changed, e.g. after an update.
$feFiles = @(
    (Join-Path $Root "frontend\package-lock.json"), (Join-Path $Root "frontend\package.json"),
    (Join-Path $Root "frontend\index.html"), (Join-Path $Root "frontend\vite.config.ts")
) + @(Get-ChildItem (Join-Path $Root "frontend\src") -Recurse -File | ForEach-Object { $_.FullName })
$feHash = Get-FilesHash $feFiles
$oldFe = if (Test-Path $DistStamp) { (Get-Content $DistStamp -TotalCount 1) } else { "" }
$haveDist = Test-Path (Join-Path $Dist "index.html")
if (-not $built -and ((-not $haveDist) -or ($oldFe -ne $feHash))) {
    Say "  The web page needs to be (re)built. This takes about a minute."
    Push-Location (Join-Path $Root "frontend")
    try {
        $lockOld = if (Test-Path $DistStamp) { (Get-Content $DistStamp | Select-Object -Skip 1 -First 1) } else { "" }
        $lockNow = Get-FilesHash @((Join-Path $Root "frontend\package-lock.json"))
        if (-not (Test-Path "node_modules") -or $lockOld -ne $lockNow) {
            & npm ci
            if ($LASTEXITCODE -ne 0) { Stop-WithProblem "Installing the web page's parts (npm ci) failed; see the messages above." @(
                "Check your internet connection and double-click 'Start MusiFind' again.") }
        }
        & npm run build
        if ($LASTEXITCODE -ne 0) { Stop-WithProblem "Building the web page (npm run build) failed; see the messages above." @(
            "Run the launcher again with -Setup, or send the text of this window for help.") }
    } finally { Pop-Location }
    $built = $true
}
if ($built) {
    $lockNow = Get-FilesHash @((Join-Path $Root "frontend\package-lock.json"))
    Set-Content -Path $DistStamp -Value @($feHash, $lockNow) -Encoding ASCII
    Good "Web page ready."
}
if (-not (Test-Path (Join-Path $Dist "index.html"))) {
    Stop-WithProblem "The web page was not built." @("Run the launcher again with -Setup.")
}

# Offer a desktop shortcut once, after the first successful setup.
$ShortcutAsked = Join-Path $Venv "musifind-shortcut-asked.txt"
if (-not (Test-Path $ShortcutAsked)) {
    if (Ask-YesNo "Put a 'MusiFind' shortcut on your desktop, so you can start it from there next time?") {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "scripts\create-desktop-shortcut.ps1")
    }
    Set-Content -Path $ShortcutAsked -Value "asked" -Encoding ASCII
}

# ---------------------------------------------------------------- 4. start
Step "Step 4 of 4: starting MusiFind"
if (Test-MusiFind $Port) {
    Good "MusiFind is already running in another window. Opening it in your browser."
    Start-Process "http://127.0.0.1:$Port"
    exit 0
}
if (Test-Port $Port) {
    $free = $null
    foreach ($p in ($Port + 1)..($Port + 20)) { if (-not (Test-Port $p)) { $free = $p; break } }
    if (-not $free) { Stop-WithProblem "Port $Port and the next 20 are used by other programs." @("Close other programs or restart the computer, then try again.") }
    Warn "Port $Port is used by another program; using port $free instead."
    $Port = $free
}

# Same settings as scripts\run-windows.ps1. The virtual environment is used directly through
# its own python.exe, which is what "activating" it does; VIRTUAL_ENV and PATH are set too
# so anything MusiFind starts sees the same environment.
$env:VIRTUAL_ENV = $Venv
$env:Path = (Join-Path $Venv "Scripts") + ";" + $env:Path
$env:MUSIFIND_PIPELINE_PATH = Join-Path $Root "packages"
$env:MUSIFIND_FRONTEND_DIST = $Dist
if (-not $env:MUSIFIND_DATA_DIR)  { $env:MUSIFIND_DATA_DIR  = Join-Path $Root "backend\data" }
if (-not $env:MUSIFIND_MODEL_DIR) { $env:MUSIFIND_MODEL_DIR = Join-Path $Root "models" }

$url = "http://127.0.0.1:$Port"
Say ""
Write-Host "  MusiFind is starting at $url" -ForegroundColor Green
Say "  Your browser opens by itself as soon as it is ready (loading the AI models can take a minute)."
Say "  The first song also downloads about 900 MB of model files; later songs reuse them."
Write-Host "  Keep this window open while you use MusiFind. To stop it, close this window or press Ctrl+C." -ForegroundColor Yellow
Say ""

# Open the browser once the server answers (it waits for the models to load first).
Start-Job -ScriptBlock {
    param($u, $check)
    $isUp = [scriptblock]::Create($check)
    for ($i = 0; $i -lt 900; $i++) {
        if (& $isUp $u) { Start-Process $u; return }
        Start-Sleep -Seconds 2
    }
} -ArgumentList $url, $HealthCheck.ToString() | Out-Null

Set-Location (Join-Path $Root "backend")
& $Py -m uvicorn app.main:app --host 127.0.0.1 --port $Port
$code = $LASTEXITCODE
Get-Job | Stop-Job -ErrorAction SilentlyContinue
if ($code -ne 0 -and $code -ne -1073741510 -and $code -ne 3221225786) {
    # -1073741510 / 3221225786 = window closed or Ctrl+C, which is a normal way to stop.
    Stop-WithProblem "MusiFind stopped with an error (code $code). The messages above say why." @(
        "If it mentions a missing module, double-click 'Start MusiFind' again with -Setup:",
        "  open PowerShell in this folder and run:  .\`"Start MusiFind.bat`" -Setup",
        "Otherwise copy the text of this window and send it for help.")
}
Say "  MusiFind has stopped."
