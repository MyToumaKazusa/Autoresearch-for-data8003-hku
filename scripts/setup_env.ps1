param(
    [string]$PythonVersion = "3.10"
)

$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "..")

$venvCreated = $false

if (Test-Path ".venv\Scripts\python.exe") {
    $venvCreated = $true
    Write-Host "[Info] Existing virtual environment detected."
}

if (-not $venvCreated) {
    try {
        python -m venv .venv
        $venvCreated = $true
        Write-Host "[Info] Virtual environment created with python from PATH."
    }
    catch {
        Write-Host "[Warn] python from PATH is unavailable."
    }
}

if (-not $venvCreated) {
    py -3.11 -m venv .venv
    $venvCreated = $true
    Write-Host "[Info] Virtual environment created with py -3.11."
}

& .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip

pip install -r requirements.txt

Write-Host "[OK] Environment setup completed."
