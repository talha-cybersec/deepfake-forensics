@echo off
REM One-time setup for the Deepfake and AI-Voice Forensics Detector.
REM Needs internet. Takes about 10-15 minutes.
cd /d "%~dp0"
echo.
echo ==== Deepfake Detector: one-time setup ====
echo.
py -3.11 --version >nul 2>nul
if errorlevel 1 goto nopython
if not exist .venv\Scripts\python.exe py -3.11 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-app.txt
if errorlevel 1 goto fail
echo.
echo ==== Setup finished. Now double-click RUN_APP.bat ====
pause
exit /b 0
:nopython
echo Python 3.11 was not found.
echo Install it from https://www.python.org/downloads/release/python-3119/
echo Tick "Add python.exe to PATH" during install, then run SETUP.bat again.
pause
exit /b 1
:fail
echo Installing packages failed. Check the internet connection and run SETUP.bat again.
pause
exit /b 1
