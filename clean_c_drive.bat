@echo off
setlocal
cd /d "%~dp0"

set "NO_PAUSE="
set "PS_ARGS="
:parse_args
if "%~1"=="" goto :run
if /i "%~1"=="--no-pause" (
    set "NO_PAUSE=1"
) else (
    set "PS_ARGS=%PS_ARGS% %1"
)
shift
goto :parse_args

:run
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\clean_c_drive.ps1"%PS_ARGS%
set "RC=%errorlevel%"
if not defined NO_PAUSE pause
exit /b %RC%
