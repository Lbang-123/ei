$ErrorActionPreference = "Stop"

$root = "C:\Users\Lenovo\Desktop\drowning-detection"
$runRoot = Join-Path $root "runs\figshare_underwater_v5_replay_x2_20e\yolov5s_from_v3_seed0"
$resultsPath = Join-Path $runRoot "results.csv"
$weightsPath = Join-Path $runRoot "weights\best.pt"
$statusPath = Join-Path $root "reports\drowning_figshare_v5\test_status.txt"
$deadline = (Get-Date).AddHours(3)

"waiting=$(Get-Date -Format o)" | Set-Content -LiteralPath $statusPath -Encoding utf8

while ($true) {
    $epochCount = 0
    if (Test-Path -LiteralPath $resultsPath) {
        $epochCount = (Import-Csv -LiteralPath $resultsPath).Count
    }
    if ($epochCount -ge 20 -and (Test-Path -LiteralPath $weightsPath)) {
        break
    }
    if ((Get-Date) -gt $deadline) {
        throw "Timed out waiting for the 20-epoch v5 run."
    }
    Start-Sleep -Seconds 10
}

Set-Location -LiteralPath $root
"frozen_test=$(Get-Date -Format o)" |
    Add-Content -LiteralPath $statusPath -Encoding utf8
& python.exe val.py `
    --weights $weightsPath `
    --data data/drowning_2k_plus_figshare_underwater_v5_replay_x2.yaml `
    --task test `
    --img 640 `
    --batch-size 16 `
    --device 0 `
    --workers 2 `
    --project runs/figshare_underwater_v5_replay_x2_20e_test `
    --name frozen_best_seed0 `
    --exist-ok
if ($LASTEXITCODE -ne 0) {
    throw "v5 frozen test failed with exit code $LASTEXITCODE"
}

"external_test=$(Get-Date -Format o)" |
    Add-Content -LiteralPath $statusPath -Encoding utf8
& python.exe val.py `
    --weights $weightsPath `
    --data data/drowning_2k_plus_figshare_underwater_v5_external.yaml `
    --task test `
    --img 640 `
    --batch-size 16 `
    --device 0 `
    --workers 2 `
    --project runs/figshare_underwater_v5_replay_x2_20e_test `
    --name external_best_seed0 `
    --exist-ok
if ($LASTEXITCODE -ne 0) {
    throw "v5 external test failed with exit code $LASTEXITCODE"
}

"completed=$(Get-Date -Format o)" |
    Add-Content -LiteralPath $statusPath -Encoding utf8
