# Puts a "MusiFind" shortcut on the desktop that starts "Start MusiFind.bat".
# Double-click "Start MusiFind.bat" once and answer Y when it offers this, or run:
#   powershell -ExecutionPolicy Bypass -File scripts\create-desktop-shortcut.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Bat = Join-Path $Root "Start MusiFind.bat"
if (-not (Test-Path $Bat)) { Write-Host "Could not find $Bat" -ForegroundColor Red; exit 1 }

# GetFolderPath also finds the desktop when OneDrive has moved it.
$Desktop = [Environment]::GetFolderPath("Desktop")
$Link = Join-Path $Desktop "MusiFind.lnk"

$shell = New-Object -ComObject WScript.Shell
$sc = $shell.CreateShortcut($Link)
$sc.TargetPath = $Bat
$sc.WorkingDirectory = $Root
$sc.Description = "Start MusiFind"
$icon = Join-Path $Root "scripts\musifind.ico"
if (Test-Path $icon) { $sc.IconLocation = "$icon,0" }
$sc.Save()
Write-Host "  OK   Shortcut created: $Link" -ForegroundColor Green
Write-Host "       Double-click 'MusiFind' on your desktop to start it from now on."
