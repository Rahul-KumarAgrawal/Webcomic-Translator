param(
    [string]$OutExe = ""
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir
if (-not $OutExe) {
    $OutExe = Join-Path $RootDir "WebcomicTranslator.exe"
}

$CscPath = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path $CscPath)) {
    throw "csc.exe not found at $CscPath"
}

$StageDir = Join-Path $RootDir "temp\_exe_stage"
$PayloadZip = Join-Path $RootDir "temp\_payload.zip"

if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force }
if (Test-Path $PayloadZip) { Remove-Item $PayloadZip -Force }
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

Write-Host "[BUILD] Staging clean project files..."

$CopyDirs = @(
    "autodetect",
    "core",
    "fonts",
    "manga_translator",
    "requirements",
    "scripts",
    "web"
)

foreach ($dir in $CopyDirs) {
    $src = Join-Path $RootDir $dir
    if (Test-Path $src) {
        $dst = Join-Path $StageDir $dir
        robocopy $src $dst /E /XD "__pycache__" ".pytest_cache" "sessions" ".git" /XF "*.pyc" "*.pyo" "*.log" "*.tmp" | Out-Null
    }
}

# Memory Python modules (exclude personal series/global DBs)
$MemSrc = Join-Path $RootDir "memory"
$MemDst = Join-Path $StageDir "memory"
New-Item -ItemType Directory -Path $MemDst -Force | Out-Null
foreach ($mf in @("__init__.py", "memory_manager.py", "override_checker.py")) {
    $p = Join-Path $MemSrc $mf
    if (Test-Path $p) {
        Copy-Item $p (Join-Path $MemDst $mf) -Force
    }
}

# Config example only (never bundle personal settings.yaml)
$CfgDst = Join-Path $StageDir "config"
New-Item -ItemType Directory -Path $CfgDst -Force | Out-Null
$CfgEx = Join-Path $RootDir "config\settings.yaml.example"
if (Test-Path $CfgEx) {
    Copy-Item $CfgEx (Join-Path $CfgDst "settings.yaml.example") -Force
}

# Root helper files
foreach ($rf in @("README.md", "requirements.txt", "run_web.bat", "run_batch.bat", "setup.bat")) {
    $p = Join-Path $RootDir $rf
    if (Test-Path $p) {
        Copy-Item $p (Join-Path $StageDir $rf) -Force
    }
}

Write-Host "[BUILD] Compressing payload.zip..."
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($StageDir, $PayloadZip, [System.IO.Compression.CompressionLevel]::Optimal, $false)

$ZipMB = [math]::Round((Get-Item $PayloadZip).Length / 1MB, 2)
Write-Host "[BUILD] Payload size: $ZipMB MB"

$SourceCs = Join-Path $ScriptDir "WebcomicTranslator.cs"
Write-Host "[BUILD] Compiling $OutExe ..."

$WpfDir = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\WPF"

& $CscPath `
    /nologo `
    /target:winexe `
    /platform:anycpu `
    /optimize+ `
    /out:"$OutExe" `
    /lib:"$WpfDir" `
    /resource:"$PayloadZip,WebcomicTranslator.payload.zip" `
    /r:System.dll `
    /r:System.Xaml.dll `
    /r:System.Windows.Forms.dll `
    /r:System.IO.Compression.dll `
    /r:System.IO.Compression.FileSystem.dll `
    /r:WindowsBase.dll `
    /r:PresentationCore.dll `
    /r:PresentationFramework.dll `
    "$SourceCs"

if ($LASTEXITCODE -ne 0) {
    throw "csc.exe compilation failed with exit code $LASTEXITCODE"
}

Remove-Item $StageDir -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item $PayloadZip -Force -ErrorAction SilentlyContinue

$ExeMB = [math]::Round((Get-Item $OutExe).Length / 1MB, 2)
Write-Host "[BUILD] SUCCESS: $OutExe ($ExeMB MB)"
