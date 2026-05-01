param(
    [ValidateSet("nfe50", "nfe20")]
    [string]$Budget = "nfe50",
    [int]$NumImages = 5000,
    [int]$BatchSize = 100,
    [ValidateSet("auto", "gpu", "cpu")]
    [string]$EvalDevice = "auto"
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

.\.venv\Scripts\python.exe -m src.autoresearch.runner baseline --budget $Budget --num-images $NumImages --batch-size $BatchSize --eval-device $EvalDevice
