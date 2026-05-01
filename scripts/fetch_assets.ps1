param(
    [string]$EdmRepoUrl = "https://github.com/NVlabs/edm.git",
    [string]$CheckpointUrl = "https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/baseline/baseline-cifar10-32x32-uncond-vp.pkl",
    [string]$FidRefUrl = "https://nvlabs-fi-cdn.nvidia.com/edm/fid-refs/cifar10-32x32.npz"
)

$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "..")

New-Item -ItemType Directory -Force -Path external | Out-Null
New-Item -ItemType Directory -Force -Path artifacts\checkpoints | Out-Null
New-Item -ItemType Directory -Force -Path artifacts\stats | Out-Null

if (-not (Test-Path "external\edm")) {
    git clone $EdmRepoUrl external\edm
} else {
    Write-Host "[Skip] external/edm already exists."
}

$patchScript = "scripts\patch_edm.py"
if (Test-Path $patchScript) {
    python $patchScript --edm-path external\edm
} else {
    Write-Host "[Warn] Patch script not found: $patchScript"
}

$ckptPath = "artifacts\checkpoints\baseline-cifar10-32x32-uncond-vp.pkl"
if (-not (Test-Path $ckptPath)) {
    Invoke-WebRequest -Uri $CheckpointUrl -OutFile $ckptPath
} else {
    Write-Host "[Skip] checkpoint already exists."
}

$fidRefPath = "artifacts\stats\cifar10_ref_stats.npz"
if (-not (Test-Path $fidRefPath)) {
    Invoke-WebRequest -Uri $FidRefUrl -OutFile $fidRefPath
} else {
    Write-Host "[Skip] FID reference stats already exists."
}

Write-Host "[OK] Assets are ready."
