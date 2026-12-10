@echo off
REM Windows launcher: double-click, or run "run_all.bat" in cmd / PowerShell.
cd /d "%~dp0"
python run_all.py %*
pause
