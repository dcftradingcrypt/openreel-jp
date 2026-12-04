@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "PYLAUNCHER_ALLOW_INSTALL="
set "PYLAUNCHER_ALWAYS_INSTALL="
set "PYLAUNCHER_DRYRUN="
set "_OPENREEL_NONINTERACTIVE="
set "_OPENREEL_PYTHON="
set "_OPENREEL_EXIT=1"
if /i "%~1"=="--non-interactive" set "_OPENREEL_NONINTERACTIVE=1"

pushd "%~dp0" >nul 2>&1
if errorlevel 1 goto directory_failed
echo OpenReel JP - Setup
>"setup.log" echo OpenReel JP Windows setup - interpreter selection
if errorlevel 1 goto log_failed
if not exist "pyproject.toml" goto files_missing
if not exist "src\openreel\studio\cli.py" goto files_missing
if not exist "tools\setup_windows.py" goto files_missing

echo Finding a working Python 3.11 or newer...
call :probe py -3.12
call :probe py -3.13
call :probe py -3.11
call :probe py -3
call :probe python
call :probe python3
if exist ".venv\Scripts\python.exe" call :probe ".venv\Scripts\python.exe"
if not defined _OPENREEL_PYTHON goto python_missing

%_OPENREEL_PYTHON% "tools\setup_windows.py" --non-interactive
set "_OPENREEL_EXIT=%errorlevel%"
if "%_OPENREEL_EXIT%"=="0" goto finish
echo.
echo Setup did not finish. The failed step is shown above.
echo Details: "%~dp0setup.log"
goto finish

:probe
if defined _OPENREEL_PYTHON exit /b 0
>>"setup.log" echo Checking: %*
%* -c "import sys; print(sys.version); raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >>"setup.log" 2>&1
if errorlevel 1 exit /b 0
set "_OPENREEL_PYTHON=%*"
exit /b 0

:python_missing
echo Python 3.11 or newer could not be started.
echo Install Python 3.12 from https://www.python.org/downloads/ and run setup again.
echo Close this window before retrying. See GETTING_STARTED_JA.md for help.
>>"setup.log" echo FAILED: no working Python 3.11 or newer found.
echo Details: "%~dp0setup.log"
goto finish

:files_missing
echo Required application files are missing. Extract ALL files from the ZIP first.
echo Open setup-windows.cmd inside the fully extracted folder.
>>"setup.log" echo FAILED: incomplete source folder. Extract the complete ZIP.
goto finish

:log_failed
echo Could not write setup.log. Move the extracted folder to a writable location.
goto finish

:directory_failed
echo Could not open the application folder. Extract ALL files from the ZIP first.
if not defined _OPENREEL_NONINTERACTIVE pause
endlocal & exit /b 1

:finish
popd
if not defined _OPENREEL_NONINTERACTIVE pause
endlocal & exit /b %_OPENREEL_EXIT%
