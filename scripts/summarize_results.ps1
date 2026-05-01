
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

& .\.venv\Scripts\Activate.ps1

python -m src.autoresearch.runner summarize
