@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
set PYTHONUTF8=1

cd /d "%~dp0"
if not exist "%~dp0temp" mkdir "%~dp0temp"
set "TEMP=%~dp0temp"
set "TMP=%~dp0temp"
set "TMPDIR=%~dp0temp"

set "PYTHON="

if exist "runtime\.python_path.txt" (
    set /p PYTHON=<runtime\.python_path.txt
) else if exist ".python_path.txt" (
    set /p PYTHON=<.python_path.txt
)

if not defined PYTHON (
    if exist ".\runtime\python\python.exe"  set "PYTHON=.\runtime\python\python.exe"
    if exist ".\python\python.exe"          set "PYTHON=.\python\python.exe"
    if exist ".\venv\Scripts\python.exe"    set "PYTHON=.\venv\Scripts\python.exe"
)

if not defined PYTHON (
    python --version >nul 2>&1
    if not errorlevel 1 set "PYTHON=python"
)

if not defined PYTHON (
    echo [ERROR] Python not found. Please run setup.bat first!
    pause & exit /b 1
)

echo [BATCH] Using Python: %PYTHON%
"%PYTHON%" core\batch_processor.py %*
pause
