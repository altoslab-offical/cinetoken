@echo off
rem Double-click to install CineToken on Windows (add -Agents to also register Claude Code / Antigravity).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install-windows.ps1" %*
pause
