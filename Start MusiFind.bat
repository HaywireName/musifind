@echo off
rem Double-click this file to start MusiFind. It checks everything, sets up what is
rem missing, starts MusiFind and opens it in your browser. Keep the window open while
rem you use MusiFind; close it to stop.
title MusiFind
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start-windows.ps1" %*
if errorlevel 1 (
    echo.
    echo   Press any key to close this window.
    pause >nul
)
