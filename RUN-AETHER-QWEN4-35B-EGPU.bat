@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo [ERROR] Python 3 not found. Install Python 3.9+ and enable "Add python.exe to PATH".
  pause
  exit /b 1
)

rem Aether-Hetero dual-GPU OpenAI API server (default: 1 slot, 128K, K=18, port 8080)
%PY% "%~dp0launch.py" aether %*
if errorlevel 1 pause
