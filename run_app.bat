@echo off
REM Double-click launcher for the scRNA-seq Harmony app (Windows).
REM Creates the app's environment and installs its packages on first run,
REM then opens the app in your browser at http://localhost:8501.
REM Press Ctrl+C in this window to stop the app.
cd /d "%~dp0"
py run_app.py %*
if errorlevel 1 (
  echo.
  echo The launcher stopped with an error. If Python was not found, install
  echo Python 3.12 from https://www.python.org/downloads/ and tick
  echo "Add python.exe to PATH" during setup, then double-click this again.
  pause
)
