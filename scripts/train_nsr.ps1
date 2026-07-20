param(
    [Parameter(Mandatory = $true)] [string]$CheckpointDir,
    [Parameter(Mandatory = $true)] [ValidateSet("ETTh1", "ETTh2", "ETTm1", "ETTm2", "ECL", "EXG", "ILI", "Solar", "Traffic")] [string]$Dataset,
    [int]$Seed = 1,
    [int]$BatchSize = 8,
    [string]$OutDir = "",
    [string]$PythonExe = "C:\Users\fangyang\anaconda3\envs\fang_3_9\python.exe",
    [string]$Device = "cuda:0",
    [switch]$FastEval
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    $checkpoint = (Resolve-Path $CheckpointDir).Path
    if ([string]::IsNullOrWhiteSpace($OutDir)) {
        $OutDir = ".\results\benchmark_pridge_nsr\$Dataset\seed$Seed"
    }
    $cliArgs = @(
        ".\tools\train_exposure_response_alignment.py",
        "--ckpt_dir=$checkpoint",
        "--dataset_type=$Dataset",
        "--device=$Device",
        "--batch_size=$BatchSize",
        "--minisample=1",
        "--seed=$Seed",
        "--eval_seed=20260801",
        "--out_dir=$OutDir",
        "--epochs=5",
        "--train_batches=32",
        "--lr=0.0005",
        "--hidden=64",
        "--max_ratio=2.0",
        "--identity_weight=0.05",
        "--train_start=pridge",
        "--target_mode=truth",
        "--train_group_size=1",
        "--state_weight=0.25",
        "--strength_grid=0,0.25,0.5,0.75",
        "--diagnostic_batches=0"
    )
    if ($FastEval) { $cliArgs += "--fast_eval" }
    & $PythonExe @cliArgs
    if ($LASTEXITCODE -ne 0) { throw "NSR training/evaluation failed: $LASTEXITCODE" }
}
finally {
    Pop-Location
}
