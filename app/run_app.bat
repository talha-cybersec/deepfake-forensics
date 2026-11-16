@echo off
REM Double-click to start the Deepfake & AI-Voice Forensics Detector.
cd /d "%~dp0\.."
if not exist models\fusion_model.json (
  echo The trained models are missing. Put them in the "models" folder first ^(see README^).
  pause
  exit /b 1
)
call .venv\Scripts\activate
python app\app.py %*
pause
