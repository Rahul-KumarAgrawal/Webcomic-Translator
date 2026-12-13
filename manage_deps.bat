@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
if not exist "%~dp0temp" mkdir "%~dp0temp"
set "TEMP=%~dp0temp"
set "TMP=%~dp0temp"
set "TMPDIR=%~dp0temp"

set "PYTHON="
if exist "runtime\.python_path.txt" set /p PYTHON=<"runtime\.python_path.txt"
if "!PYTHON!"=="" if exist ".python_path.txt" set /p PYTHON=<".python_path.txt"
if "!PYTHON!"=="" if exist "runtime\python\python.exe" set "PYTHON=.\runtime\python\python.exe"
if "!PYTHON!"=="" if exist "python\python.exe" set "PYTHON=.\python\python.exe"
if "!PYTHON!"=="" if exist "venv\Scripts\python.exe" set "PYTHON=.\venv\Scripts\python.exe"
if "!PYTHON!"=="" set "PYTHON=python"

if "%~1"=="" (
    echo Usage: manage_deps.bat ^<status^|doctor^|freeze-lock^|install^|upgrade^> [module] [--dry-run]
    echo Modules: core, ml-cuda, ocr-ppocr, ocr-vlm, ocr-extra, translators, all
    exit /b 1
)

"%PYTHON%" scripts\manage_deps.py %*
exit /b %errorlevel%
