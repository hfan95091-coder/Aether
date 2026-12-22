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

rem Strata single-user 128K + Web monitor (needs strata_home in config.json)
%PY% "%~dp0launch.py" strata 128k --web %*
if errorlevel 1 pause
