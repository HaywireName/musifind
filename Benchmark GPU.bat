@echo off
rem Double-click this file to measure how fast MusiFind separates a song on this computer's
rem graphics card (for example an AMD Radeon RX 6600 XT), compared with the CPU. It asks for a
rem song, takes a few minutes, and saves the results in the "benchmark-results" folder.
rem Run "Start MusiFind.bat" once before this, so that everything is set up.
title MusiFind GPU benchmark
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\benchmark-windows.ps1" %*
echo.
echo   Press any key to close this window.
pause >nul
