$ErrorActionPreference = "Stop"

$workspace = "D:\vsproject\TIMESERIES\NsDiff"
$historyPath = Join-Path $workspace "diagnostics\formal_t20_t1000_crps\t1000_pridge_ckpt\training_history.json"
$originalPid = 65240

while ($true) {
    if (Test-Path -LiteralPath $historyPath) {
        $history = Get-Content -LiteralPath $historyPath -Raw | ConvertFrom-Json
        if ($history.Count -ge 10) {
            Stop-Process -Id $originalPid -Force -ErrorAction SilentlyContinue
            Start-Sleep -Seconds 2
            $python = "C:\Users\fangyang\anaconda3\envs\fang_3_9\python.exe"
            $script = Join-Path $workspace "tools\formal_t20_t1000_crps_decomposition.py"
            $stdout = Join-Path $workspace "diagnostics\formal_t20_t1000_crps\resume_stdout.log"
            $stderr = Join-Path $workspace "diagnostics\formal_t20_t1000_crps\resume_stderr.log"
            $arguments = @(
                $script,
                "--out_dir", "diagnostics\formal_t20_t1000_crps",
                "--device", "cuda:0",
                "--seed", "1",
                "--draws", "100",
                "--sample_group", "4",
                "--max_epochs", "10",
                "--patience", "5"
            )
            Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr
            break
        }
    }
    Start-Sleep -Seconds 5
}
