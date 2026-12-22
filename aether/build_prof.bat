@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo [ERROR] Python 3 not found. Install Python 3.9+ first.
  exit /b 1
)

%PY% "%~dp0..\build_aether.py" --prof %*
exit /b %ERRORLEVEL%
