@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul

REM ===========================================================================
REM  CBZ Translator — Setup Script
REM  Ensures CRLF line endings and UTF-8 encoding.
REM ===========================================================================

REM Suppress all "not on PATH" warnings globally
set PIP_NO_WARN_SCRIPT_LOCATION=1

cd /d "%~dp0"
if not exist "%~dp0temp" mkdir "%~dp0temp"
set "TEMP=%~dp0temp"
set "TMP=%~dp0temp"
set "TMPDIR=%~dp0temp"

echo.
echo  +--------------------------------------------------+
echo  ^|      CBZ Translator — Automated Setup           ^|
echo  ^|   (Waifu2x, EasyOCR ^& Batch Pipeline)        ^|
echo  +--------------------------------------------------+
echo.
echo [SETUP] Working directory: %CD%

REM -- Detect Python --
set "PYTHON="

if exist ".\runtime\python\python.exe" (
    set "PYTHON=.\runtime\python\python.exe"
    echo [SETUP] Using local Python: .\runtime\python\python.exe
    goto :python_found
)

if exist ".\venv\Scripts\python.exe" (
    set "PYTHON=.\venv\Scripts\python.exe"
    echo [SETUP] Using existing virtual environment: .\venv\
    goto :python_found
)

REM Try system Python
python --version >nul 2>&1
if not errorlevel 1 (
    for /f "tokens=*" %%V in ('python --version 2^>^&1') do set "SYS_PY_VER=%%V"
    echo.
    echo  [SYSTEM PYTHON FOUND]
    echo  Version: !SYS_PY_VER!
    echo.
    echo  [1] Use system Python (creates ./venv/)
    echo  [2] Install standalone Python (downloads to ./python/)
    echo.
    set /p "PY_CHOICE=Enter choice (1 or 2): "
    if "!PY_CHOICE!"=="2" goto :install_standalone_python
    
    echo [SETUP] Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause & exit /b 1
    )
    set "PYTHON=.\venv\Scripts\python.exe"
    goto :python_found
)

REM Try python3
python3 --version >nul 2>&1
if not errorlevel 1 (
    echo [SETUP] Creating virtual environment with python3...
    python3 -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause & exit /b 1
    )
    set "PYTHON=.\venv\Scripts\python.exe"
    goto :python_found
)

echo [ERROR] Python not found! Download from https://www.python.org/
pause & exit /b 1

:install_standalone_python
echo [SETUP] Downloading standalone Python 3.10...
if not exist "runtime\python" mkdir runtime\python
set "PY_ZIP=python310.zip"
powershell -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.10.11/python-3.10.11-embed-amd64.zip' -OutFile '%PY_ZIP%' -UseBasicParsing"
if errorlevel 1 (echo [ERROR] Download failed. & pause & exit /b 1)
powershell -Command "Expand-Archive -Path '%PY_ZIP%' -DestinationPath '.\runtime\python' -Force"
del /q "%PY_ZIP%"
if exist "runtime\python\python310._pth" (
    powershell -Command "$c = (Get-Content 'runtime\python\python310._pth') -replace '#import site','import site'; if ($c -notcontains '..\..') { $c = $c -replace '^\.\.$', \"..`r`n..\..\" }; Set-Content 'runtime\python\python310._pth' $c"
)
powershell -Command "Invoke-WebRequest -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile 'get-pip.py' -UseBasicParsing"
.\runtime\python\python.exe get-pip.py --quiet
del /q get-pip.py
set "PYTHON=.\runtime\python\python.exe"

:python_found
if not defined PYTHON (
    echo [ERROR] Python path resolution failed.
    pause & exit /b 1
)
for /f "tokens=*" %%V in ('"%PYTHON%" --version 2^>^&1') do echo [SETUP] Found: %%V

REM -- Create Folders --
echo [SETUP] Creating folder structure...
for %%D in (input output logs fonts core memory memory\global memory\series models models\detection models\ocr models\inpainting models\font models\upscaling models\translation models\translation\base models\translation\finetuned models\cache runtime deploy web web\templates web\static config) do (
    if not exist "%%D" mkdir "%%D"
)
for %%P in (core memory web) do (
    if not exist "%%P\__init__.py" type nul > "%%P\__init__.py"
)

REM -- Pip Setup --
echo [SETUP] Updating pip...
"%PYTHON%" -m pip install --upgrade pip setuptools wheel --quiet

REM -- Check for Node.js (npx) for ngrok --
call npx --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo  [!] WARNING: Node.js (npx) not found!
    echo      The permanent ngrok tunnel in run_web.bat requires Node.js.
    echo      Download it here: https://nodejs.org/
    echo.
) else (
    echo [SETUP] Node.js (npx) found.
)

REM -- Phase 1: Modular Base, Core & CUDA ML Layers --
echo [SETUP] Installing modular Core and PyTorch CUDA 12.6 ML layers (constraints locked)...
"%PYTHON%" -m pip install -r requirements\core.txt -c requirements\constraints.txt
"%PYTHON%" -m pip install -r requirements\ml-cuda.txt -c requirements\constraints.txt
if errorlevel 1 (
    echo [WARNING] CUDA wheel install reported an issue, falling back to default PyTorch resolution...
    "%PYTHON%" -m pip install torch torchvision -c requirements\constraints.txt
)

REM -- Phase 2: Modular OCR Engines (PP-OCR, VLM, Extra OCR) --
echo [SETUP] Installing modular OCR layers (PP-OCRv5/PaddleOCR, VLM, Extra)...
"%PYTHON%" -m pip install -r requirements\ocr-ppocr.txt -c requirements\constraints.txt
"%PYTHON%" -m pip install -r requirements\ocr-vlm.txt -c requirements\constraints.txt
"%PYTHON%" -m pip install -r requirements\ocr-extra.txt -c requirements\constraints.txt

REM -- Phase 3: Modular Translators & APIs --
echo [SETUP] Installing modular Translator & Language Detection layer...
"%PYTHON%" -m pip install -r requirements\translators.txt -c requirements\constraints.txt

REM -- Phase 4: Git/VCS Extras & ONNX Runtime Conflict Guard --
echo [SETUP] Installing Segment-Anything and ensuring onnxruntime-gpu stays active...
"%PYTHON%" -m pip install --no-deps git+https://github.com/facebookresearch/segment-anything.git 2>nul
"%PYTHON%" -m pip uninstall -y onnxruntime 2>nul
"%PYTHON%" -m pip install --force-reinstall --no-deps onnxruntime-gpu -c requirements\constraints.txt

REM -- Phase 6: Database Initialization --
echo [SETUP] Initializing database...
"%PYTHON%" scripts\setup_init_db.py

REM -- Phase 7: Model Downloads --
echo [SETUP] Checking current AI models in ./models/ ...
set "NEED_MODELS=0"
for %%M in (
    "models\detection\ogkalu-text-stable"
    "models\detection\ogkalu-bubble-stable\comic-speech-bubble-detector.pt"
    "models\detection\koharu-layout-highres\model.safetensors"
    "models\detection\comictextdetector.pt.onnx"
    "models\ocr\hayai-ocr-v2.7-supernova\model.safetensors"
    "models\ocr\baberu-ocr\onnx\vision_fp16.onnx"
    "models\ocr\manga-ocr-base"
    "models\ocr\manga-ocr-ar-experimental\model.safetensors"
    "models\ocr\pororo"
    "models\inpainting\mayo_panel_cleaner.pt"
    "models\inpainting\aot-inpainting\aot.onnx"
    "models\inpainting\ogkalu\lama-manga-dynamic.onnx"
    "models\font\font-detection\font-detector_int8.onnx"
) do (
    if not exist "%%~M" set "NEED_MODELS=1"
)
if "!NEED_MODELS!"=="1" (
    echo [SETUP] Downloading missing detection, OCR, inpainting, and font models...
    "%PYTHON%" scripts\download_new_models.py
) else (
    echo [SETUP] All required models already present in ./models/.
)

REM -- Final Verification --
echo [SETUP] Verifying installation via manage_deps doctor...
"%PYTHON%" scripts\manage_deps.py doctor
if errorlevel 1 (
    echo [ERROR] Verification failed. Some packages are missing.
) else (
    echo [SETUP] All core packages verified.
)

echo %PYTHON%> runtime\.python_path.txt
echo [SETUP] Setup Complete!
pause
