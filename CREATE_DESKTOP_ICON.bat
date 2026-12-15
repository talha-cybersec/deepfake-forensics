@echo off
REM Double-click once: puts a "Deepfake Detector" icon on your desktop.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=[Environment]::GetFolderPath('Desktop'); $s=(New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d 'Deepfake Detector.lnk')); $s.TargetPath='%~dp0RUN_APP.bat'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%~dp0app\dff.ico'; $s.Description='Start the Deepfake and AI-Voice Forensics Detector'; $s.Save(); Write-Host ('Done. The Deepfake Detector icon is now on: ' + $d)"
pause
