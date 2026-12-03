@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo 最初に setup-windows.cmd を実行してください。
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m openreel.studio.cli serve
if errorlevel 1 pause
