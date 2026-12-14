<#
.SYNOPSIS
    Safely cleans regenerable temporary files, crash dumps, and package caches on C:.
.DESCRIPTION
    Removes leftover temp directories (including cbz_output_*), Python crash dumps,
    and regenerable package caches (pip, uv, npm) while skipping files currently locked
    by running Windows processes.
#>
param(
    [switch]$DryRun,
    [switch]$IncludeProjectTemp,
    [switch]$IncludeRecycleBin
)

$ErrorActionPreference = 'SilentlyContinue'

function Get-FreeGB {
    $drive = Get-PSDrive -Name C
    return [math]::Round($drive.Free / 1GB, 2)
}

function Get-DirBytes {
    param([string]$Path, [string]$Filter = '*')
    if (-not (Test-Path -LiteralPath $Path)) { return 0L }
    $sum = 0L
    Get-ChildItem -LiteralPath $Path -Filter $Filter -Force -ErrorAction SilentlyContinue | ForEach-Object {
        if ($_.PSIsContainer) {
            $s = (Get-ChildItem -LiteralPath $_.FullName -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
            if ($s) { $sum += [long]$s }
        } else {
            $sum += [long]$_.Length
        }
    }
    return $sum
}

function Clear-Target {
    param(
        [string]$Label,
        [string]$Path,
        [string]$Filter = '*'
    )
    if (-not (Test-Path -LiteralPath $Path)) {
        Write-Host ("  [SKIP] {0,-28} (not found)" -f $Label)
        return
    }

    $beforeBytes = Get-DirBytes -Path $Path -Filter $Filter
    $beforeGB = [math]::Round($beforeBytes / 1GB, 2)

    if ($DryRun) {
        Write-Host ("  [DRY ] {0,-28} {1,6:N2} GB  ({2})" -f $Label, $beforeGB, $Path)
        return
    }

    Get-ChildItem -LiteralPath $Path -Filter $Filter -Force -ErrorAction SilentlyContinue | ForEach-Object {
        Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction SilentlyContinue
    }

    $afterBytes = Get-DirBytes -Path $Path -Filter $Filter
    $freedGB = [math]::Round(([math]::Max(0L, $beforeBytes - $afterBytes)) / 1GB, 2)
    $remGB = [math]::Round($afterBytes / 1GB, 2)
    Write-Host ("  [DONE] {0,-28} freed {1,6:N2} GB  (remaining {2,5:N2} GB)" -f $Label, $freedGB, $remGB)
}

$startFree = Get-FreeGB
Write-Host ""
Write-Host "============================================================"
Write-Host ("  C: Drive Cleanup  |  Free before: {0:N2} GB" -f $startFree)
if ($DryRun) { Write-Host "  MODE: DRY RUN (no files will be deleted)" }
Write-Host "============================================================"

$targets = @(
    @{ Label = "User Temp (AppData\Temp)"; Path = "$env:LOCALAPPDATA\Temp";       Filter = "*" }
    @{ Label = "Windows Temp";             Path = "C:\Windows\Temp";              Filter = "*" }
    @{ Label = "Python CrashDumps";        Path = "$env:LOCALAPPDATA\CrashDumps"; Filter = "*.dmp" }
    @{ Label = "pip cache";                Path = "$env:LOCALAPPDATA\pip\cache";  Filter = "*" }
    @{ Label = "uv cache";                 Path = "$env:LOCALAPPDATA\uv\cache";   Filter = "*" }
    @{ Label = "npm cache";                Path = "$env:LOCALAPPDATA\npm-cache";  Filter = "*" }
)

foreach ($t in $targets) {
    Clear-Target -Label $t.Label -Path $t.Path -Filter $t.Filter
}

if ($IncludeProjectTemp) {
    $projectTemp = Join-Path (Split-Path -Parent $PSScriptRoot) "temp"
    Clear-Target -Label "Project ./temp (cbz_*)" -Path $projectTemp -Filter "cbz_*"
}

if ($IncludeRecycleBin) {
    if ($DryRun) {
        Write-Host "  [DRY ] C: Recycle Bin                (would empty)"
    } else {
        Clear-RecycleBin -DriveLetter C -Force -ErrorAction SilentlyContinue
        Write-Host "  [DONE] C: Recycle Bin                emptied"
    }
}

$endFree = Get-FreeGB
$totalFreed = [math]::Round($endFree - $startFree, 2)
Write-Host "------------------------------------------------------------"
Write-Host ("  Free after: {0:N2} GB  (Delta: +{1:N2} GB)" -f $endFree, $totalFreed)
Write-Host "============================================================"
Write-Host ""
