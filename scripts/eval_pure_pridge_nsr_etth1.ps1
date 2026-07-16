param(
    [Parameter(Mandatory = $true)] [string]$CheckpointDir,
    [Parameter(Mandatory = $true)] [string]$AdapterPath,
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
    $adapter = (Resolve-Path $AdapterPath).Path
    $cliArgs = @(
        ".\tools\eval_pridge_nsr.py",
        "--ckpt_dir=$checkpoint",
        "--adapter_path=$adapter",
        "--out_dir=.\results\pure_pridge_nsr\seed$Seed",
        "--dataset_type=ETTh1",
        "--device=$Device",
        "--batch_size=8",
        "--minisample=1",
        "--seed=$Seed",
        "--eval_seed=20260801",
        "--strength_grid=0.25,0.5,0.75,1.0"
    )
    if ($FastEval) { $cliArgs += "--fast_eval" }
    & $PythonExe @cliArgs
    if ($LASTEXITCODE -ne 0) { throw "Pure PRIDGE+NSR evaluation failed: $LASTEXITCODE" }
}
finally {
    Pop-Location
}
