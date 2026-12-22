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
  echo [ERROR] 未找到 Python 3，请先安装 Python 3.9+ 并勾选 "Add python.exe to PATH"。
  echo         下载地址: https://www.python.org/downloads/windows/
  pause
  exit /b 1
)

%PY% "%~dp0setup_env.py" %*
echo.
pause
