@echo off
REM Starts the app. It opens in your browser at http://127.0.0.1:7860
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run SETUP.bat first.
  pause
  exit /b 1
)
call app\run_app.bat
