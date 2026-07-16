param(
    [string]$PythonExe = "C:\Users\fangyang\anaconda3\envs\fang_3_9\python.exe",
    [string]$Device = "cuda:0",
    [switch]$FastEval
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    $fast = if ($FastEval) { "True" } else { "False" }
    $cliArgs = @(
        ".\src\experiments\NsDiff.py",
        "--model_type=NsDiff_ETTh1_SCDIFF_PRIDGE",
        "--dataset_type=ETTh1",
        "--device=$Device",
        "--num_worker=0",
        "--batch_size=32",
        "--horizon=1",
        "--pred_len=192",
        "--windows=168",
        "--diffusion_steps=20",
        "--beta_schedule=linear",
        "--beta_start=0.0001",
        "--beta_end=0.01",
        "--load_pretrain=False",
        "--epochs=10",
        "--patience=5",
        "--use_msm=False",
        "--use_sigma_y0=False",
        "--use_ns_correction=False",
        "--use_terminal_adapter=0",
        "--terminal_start_scale=1.0",
        "--use_prior_bridge=True",
        "--prior_bridge_mode=distributional",
        "--prior_bridge_weight=0.1",
        "--prior_bridge_min_eta=0.2",
        "--prior_bridge_samples=4",
        "--prior_bridge_detach_prior=True",
        "--use_patch_stc=0",
        "--use_patch_nsc=0",
        "--use_fcp_lf=0",
        "--use_ncc=0",
        "--use_eps_amp=0",
        "--use_rclr_v1=0",
        "--use_rollout_crps_adapter=0",
        "--use_exposure_response_alignment=0",
        "--use_marginal_consistency=0",
        "--fast_val=$fast",
        "--fast_test=$fast",
        "--no_resume=True",
        "runs",
        "--seeds=[1, 1232132, 3]"
    )
    & $PythonExe @cliArgs
    if ($LASTEXITCODE -ne 0) { throw "PRIDGE training failed: $LASTEXITCODE" }
}
finally {
    Pop-Location
}

