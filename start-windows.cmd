@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "_OPENREEL_EXIT=1"
pushd "%~dp0" >nul 2>&1
if errorlevel 1 goto directory_failed
if not exist ".venv\Scripts\python.exe" goto setup_needed
".venv\Scripts\python.exe" -c "import google.genai, uvicorn; from openreel.studio.app import create_app"
if errorlevel 1 goto setup_needed
ffmpeg -version >nul 2>&1
if errorlevel 1 goto ffmpeg_missing
ffprobe -version >nul 2>&1
if errorlevel 1 goto ffmpeg_missing
".venv\Scripts\python.exe" -m openreel.studio.cli serve
set "_OPENREEL_EXIT=%errorlevel%"
goto finish

:setup_needed
echo Setup is incomplete. Run setup-windows.cmd in this folder first.
echo If setup fails, see the last lines of setup.log and GETTING_STARTED_JA.md.
goto finish

:ffmpeg_missing
echo FFmpeg and ffprobe must both be installed and available on PATH.
echo Install with: winget install --id Gyan.FFmpeg --exact
echo Then close this window and open start-windows.cmd again.
goto finish

:directory_failed
echo Could not open the application folder. Extract ALL files from the ZIP first.
pause
endlocal & exit /b 1

:finish
popd
if not "%_OPENREEL_EXIT%"=="0" pause
endlocal & exit /b %_OPENREEL_EXIT%
