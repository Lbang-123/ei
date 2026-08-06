$ErrorActionPreference = "Stop"

$root = "C:\Users\Lenovo\Desktop\drowning-detection"
$runRoot = Join-Path $root "runs\dvids_active_v4_100e\yolov5s_default_seed0_retry"
$resultsPath = Join-Path $runRoot "results.csv"
$weightsPath = Join-Path $runRoot "weights\best.pt"
$statusPath = Join-Path $root "reports\dvids_active_v4_100e_test_status.txt"
$deadline = (Get-Date).AddHours(2)

"waiting=$(Get-Date -Format o)" | Set-Content -LiteralPath $statusPath -Encoding utf8

while ($true) {
    $epochCount = 0
    if (Test-Path -LiteralPath $resultsPath) {
        $epochCount = (Import-Csv -LiteralPath $resultsPath).Count
    }
    if ($epochCount -ge 100 -and (Test-Path -LiteralPath $weightsPath)) {
        break
    }
    if ((Get-Date) -gt $deadline) {
        throw "Timed out waiting for the 100-epoch v4 run."
    }
    Start-Sleep -Seconds 10
}

"testing=$(Get-Date -Format o)" | Add-Content -LiteralPath $statusPath -Encoding utf8

Set-Location -LiteralPath $root
& python.exe val.py `
    --weights $weightsPath `
    --data data/drowning_2k_plus_dvids_active_v4.yaml `
    --task test `
    --img 640 `
    --batch-size 16 `
    --device 0 `
    --workers 2 `
    --project runs/dvids_active_v4_100e_test `
    --name best_seed0 `
    --exist-ok

if ($LASTEXITCODE -ne 0) {
    throw "Frozen test failed with exit code $LASTEXITCODE"
}

"completed=$(Get-Date -Format o)" | Add-Content -LiteralPath $statusPath -Encoding utf8
