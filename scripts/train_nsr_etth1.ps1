param(
    [Parameter(Mandatory = $true)] [string]$CheckpointDir,
    [int]$Seed = 1,
    [string]$PythonExe = "C:\Users\fangyang\anaconda3\envs\fang_3_9\python.exe",
    [string]$Device = "cuda:0",
    [switch]$FastEval
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    $checkpoint = (Resolve-Path $CheckpointDir).Path
    $cliArgs = @(
        ".\tools\train_exposure_response_alignment.py",
        "--ckpt_dir=$checkpoint",
        "--dataset_type=ETTh1",
        "--device=$Device",
        "--batch_size=8",
        "--minisample=1",
        "--seed=$Seed",
        "--eval_seed=20260801",
        "--out_dir=.\results\nsr\seed$Seed",
        "--epochs=5",
        "--train_batches=32",
        "--lr=0.0005",
        "--hidden=64",
        "--max_ratio=2.0",
        "--identity_weight=0.05",
        "--train_start=exact",
        "--target_mode=response",
        "--strength_grid=0,0.25,0.5,0.75,1.0",
        "--diagnostic_batches=0"
    )
    if ($FastEval) { $cliArgs += "--fast_eval" }
    & $PythonExe @cliArgs
    if ($LASTEXITCODE -ne 0) { throw "NSR training failed: $LASTEXITCODE" }
}
finally {
    Pop-Location
}
