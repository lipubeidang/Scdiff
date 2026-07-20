param(
    [Parameter(Mandatory = $true)] [string]$CheckpointDir,
    [Parameter(Mandatory = $true)] [string]$AdapterPath,
    [Parameter(Mandatory = $true)] [ValidateSet("ETTh1", "ETTh2", "ETTm1", "ETTm2", "ECL", "EXG", "ILI", "Solar", "Traffic")] [string]$Dataset,
    [int]$Seed = 1,
    [int]$BatchSize = 8,
    [string]$OutDir = "",
    [string]$PythonExe = "C:\Users\fangyang\anaconda3\envs\fang_3_9\python.exe",
    [string]$Device = "cuda:0",
    [switch]$DisablePridge,
    [switch]$ScreeningGate
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    $checkpoint = (Resolve-Path $CheckpointDir).Path
    $adapter = (Resolve-Path $AdapterPath).Path
    if ([string]::IsNullOrWhiteSpace($OutDir)) {
        $OutDir = ".\results\benchmark_pridge_nsr\$Dataset\seed$Seed\complete_nsr"
    }

    if ([System.IO.Path]::IsPathRooted($OutDir)) {
        $completeRoot = [System.IO.Path]::GetFullPath($OutDir)
    }
    else {
        $completeRoot = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $OutDir))
    }
    $selectionDir = Join-Path $completeRoot "selection"
    $dispersionDir = Join-Path $completeRoot "dispersion"
    $gateDir = Join-Path $completeRoot "gate"
    $contextDir = Join-Path $completeRoot "context"
    $pairedCache = Join-Path $completeRoot "paired_predictions.pt"
    New-Item -ItemType Directory -Force -Path $selectionDir, $dispersionDir, $gateDir, $contextDir | Out-Null

    # Stage A: select the reverse-chain strength after restoring baseline
    # centered residuals. This avoids rejecting NSR merely because its raw
    # ensemble is under-dispersed.
    $selectionPath = Join-Path $selectionDir "exposure_response_hybrid.json"
    if (-not (Test-Path -LiteralPath $selectionPath)) {
        $selectionArgs = @(
            ".\tools\eval_exposure_response_hybrid.py",
            "--ckpt_dir=$checkpoint",
            "--adapter_path=$adapter",
            "--out_dir=$selectionDir",
            "--dataset_type=$Dataset",
            "--device=$Device",
            "--batch_size=$BatchSize",
            "--minisample=1",
            "--seed=$Seed",
            "--eval_seed=20260801",
            "--strength_grid=0,0.1,0.25,0.5,0.75,1.0",
            "--center_grid=0.25,0.5,0.75,1.0,1.25",
            "--center_blend_grid=0"
        )
        if ($DisablePridge) { $selectionArgs += "--disable_pridge" }
        & $PythonExe @selectionArgs
        if ($LASTEXITCODE -ne 0) { throw "Complete NSR strength selection failed: $LASTEXITCODE" }
    }
    else {
        Write-Output "Resume: using $selectionPath"
    }

    $selection = Get-Content -LiteralPath $selectionPath -Raw | ConvertFrom-Json
    $strength = [double]$selection.best.strength

    # Stage B: materialize paired baseline/NSR ensembles. The conditional gate
    # later augments this cache with fit rollouts and inference-visible context.
    if (-not (Test-Path -LiteralPath $pairedCache)) {
        $dispersionArgs = @(
            ".\tools\eval_nsr_conditional_dispersion.py",
            "--ckpt_dir=$checkpoint",
            "--adapter_path=$adapter",
            "--out_dir=$dispersionDir",
            "--cache_path=$pairedCache",
            "--dataset_type=$Dataset",
            "--device=$Device",
            "--batch_size=$BatchSize",
            "--minisample=1",
            "--seed=$Seed",
            "--eval_seed=20260801",
            "--strength=$strength",
            "--residual_mode=quantile"
        )
        if ($DisablePridge) { $dispersionArgs += "--disable_pridge" }
        & $PythonExe @dispersionArgs
        if ($LASTEXITCODE -ne 0) { throw "Complete NSR paired-ensemble build failed: $LASTEXITCODE" }
    }
    else {
        Write-Output "Resume: using $pairedCache"
    }

    # Stage C: train the validation-selected conditional residual gate. ETTh1
    # uses the old 128-case protocol. Wide datasets use fewer cases so the
    # paired 100-member ensemble cache remains bounded in host memory.
    $shape = switch ($Dataset) {
        "ECL"     { @(192, 321) }
        "EXG"     { @(192, 8) }
        "ILI"     { @(60, 7) }
        "Solar"   { @(192, 137) }
        "Traffic" { @(192, 862) }
        default   { @(192, 7) }
    }
    $oldEtth1ValueBudget = 128 * 192 * 7 * 100
    $valuesPerCase = $shape[0] * $shape[1] * 100
    $targetFitCases = [Math]::Min(
        128,
        [Math]::Max(4, [Math]::Floor($oldEtth1ValueBudget / $valuesPerCase))
    )
    $fitBatches = [Math]::Max(
        1,
        [Math]::Ceiling($targetFitCases / [Math]::Max(1.0, [double]$BatchSize))
    )
    $gatePath = Join-Path $gateDir "conditional_nsr_gate.pth"
    if (-not (Test-Path -LiteralPath $gatePath)) {
        $gateArgs = @(
            ".\tools\train_nsr_conditional_gate.py",
            "--ckpt_dir=$checkpoint",
            "--adapter_path=$adapter",
            "--paired_cache=$pairedCache",
            "--out_dir=$gateDir",
            "--dataset_type=$Dataset",
            "--device=$Device",
            "--batch_size=$BatchSize",
            "--minisample=1",
            "--seed=$Seed",
            "--eval_seed=20260801",
            "--fit_batches=$fitBatches",
            "--strength=$strength",
            "--epochs=40",
            "--eval_every=5"
        )
        if ($ScreeningGate) {
            # Seed screening transfers the gate selected on ETTh1. A winning
            # seed is rerun without this switch for the full 72-case search.
            $gateArgs += @(
                "--gate_hidden_grid=16",
                "--weight_decay_grid=0.0001",
                "--identity_weight_grid=0.01",
                "--max_offset_ratio_grid=0.1"
            )
        }
        if ($DisablePridge) { $gateArgs += "--disable_pridge" }
        & $PythonExe @gateArgs
        if ($LASTEXITCODE -ne 0) { throw "Complete NSR conditional residual gate failed: $LASTEXITCODE" }
    }
    else {
        Write-Output "Resume: using $gatePath"
    }

    # Stage D: fit history-only center transport on validation data and evaluate
    # test once. PST is intentionally not part of this pipeline.
    $finalPath = Join-Path $contextDir "nsr_context_transport.json"
    if (-not (Test-Path -LiteralPath $finalPath)) {
        $contextArgs = @(
            ".\tools\eval_nsr_context_transport.py",
            "--paired_cache=$pairedCache",
            "--gate_path=$gatePath",
            "--out_dir=$contextDir",
            "--ckpt_dir=$checkpoint",
            "--dataset_type=$Dataset",
            "--device=$Device",
            "--batch_size=$BatchSize",
            "--minisample=1",
            "--seed=$Seed",
            "--eval_seed=20260801",
            "--residual_temperature_grid=1.2,1.3,1.4,1.5,1.6,1.7,1.8,2.0,2.2",
            "--temperature_qice_weight=2.0"
        )
        if ($DisablePridge) { $contextArgs += "--disable_pridge" }
        & $PythonExe @contextArgs
        if ($LASTEXITCODE -ne 0) { throw "Complete NSR context transport failed: $LASTEXITCODE" }
    }
    else {
        Write-Output "Resume: using $finalPath"
    }

    $final = Get-Content -LiteralPath $finalPath -Raw | ConvertFrom-Json
    Write-Output ("Complete NSR finished: dataset={0} seed={1} strength={2} CRPS={3} QICE={4}" -f `
        $Dataset, $Seed, $strength, $final.full_selected_test_metrics.crps, $final.full_selected_test_metrics.qice)
    Write-Output "Result: $finalPath"
}
finally {
    Pop-Location
}
