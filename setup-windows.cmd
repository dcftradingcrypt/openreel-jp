@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
echo OpenReel JP - 初回セットアップ
where py >nul 2>nul
if errorlevel 1 (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python 3.11以上が必要です。https://www.python.org/downloads/ からインストールしてください。
    pause
    exit /b 1
  )
  python -m venv .venv
) else (
  py -3 -m venv .venv
)
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
  echo Python 3.11以上でセットアップしてください。
  goto failed
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 goto failed
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo FFmpegが必要です。端末で winget install --id Gyan.FFmpeg --exact を実行し、
  echo 端末を開き直してから start-windows.cmd を実行してください。
) else (
  where ffprobe >nul 2>nul
  if errorlevel 1 (
    echo ffprobeも必要です。FFmpeg一式をインストールして端末を開き直してください。
    pause
    exit /b 1
  )
  echo セットアップが完了しました。start-windows.cmd を開いてください。
)
pause
exit /b 0
:failed
echo セットアップを完了できませんでした。上のエラーを確認してください。
pause
exit /b 1
