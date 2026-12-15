# Start MusiFind on Windows and open it in the browser.
# Easier: double-click "Start MusiFind.bat" in the main folder (it also updates and sets up).
# Run from the repository folder:  powershell -ExecutionPolicy Bypass -File scripts\run-windows.ps1
param([int]$Port = 8000)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root "backend\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "MusiFind is not set up yet. Double-click  Start MusiFind.bat  in the MusiFind folder instead; it sets everything up." }
if (-not (Test-Path (Join-Path $Root "frontend\dist\index.html"))) { throw "The web page is not built. Double-click  Start MusiFind.bat  in the MusiFind folder instead; it builds it." }

$env:MUSIFIND_PIPELINE_PATH = Join-Path $Root "packages"
$env:MUSIFIND_FRONTEND_DIST = Join-Path $Root "frontend\dist"
if (-not $env:MUSIFIND_DATA_DIR)  { $env:MUSIFIND_DATA_DIR  = Join-Path $Root "backend\data" }
# Model weights (~900 MB) download here on first use and are reused afterwards.
if (-not $env:MUSIFIND_MODEL_DIR) { $env:MUSIFIND_MODEL_DIR = Join-Path $Root "models" }

$url = "http://127.0.0.1:$Port"
Write-Host "Starting MusiFind at $url  (press Ctrl+C to stop)" -ForegroundColor Green
Write-Host "Models load at startup; the first song also downloads model files, so give it a few minutes."
Start-Job -ScriptBlock { param($u) Start-Sleep -Seconds 8; Start-Process $u } -ArgumentList $url | Out-Null

Set-Location (Join-Path $Root "backend")
& $Py -m uvicorn app.main:app --host 127.0.0.1 --port $Port
