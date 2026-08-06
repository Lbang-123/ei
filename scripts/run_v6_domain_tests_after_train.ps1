$ErrorActionPreference = "Stop"

$root = "C:\Users\Lenovo\Desktop\drowning-detection"
$runRoot = Join-Path $root "runs\drowning_v6_domain_replay_true_x2_10e_stream_w2\yolov5s_from_v5_seed0"
$resultsPath = Join-Path $runRoot "results.csv"
$weightsPath = Join-Path $runRoot "weights\best.pt"
$reportDir = Join-Path $root "reports\drowning_v6_replay_x3"
$statusPath = Join-Path $reportDir "test_status.txt"
$deadline = (Get-Date).AddHours(3)

New-Item -ItemType Directory -Force -Path $reportDir | Out-Null
"waiting=$(Get-Date -Format o)" | Set-Content -LiteralPath $statusPath -Encoding utf8

while ($true) {
    $epochCount = 0
    if (Test-Path -LiteralPath $resultsPath) {
        $epochCount = (Import-Csv -LiteralPath $resultsPath).Count
    }
    if ($epochCount -ge 7 -and (Test-Path -LiteralPath $weightsPath)) {
        break
    }
    if ((Get-Date) -gt $deadline) {
        throw "Timed out waiting for the early-stopped 7-epoch v6 domain replay run."
    }
    Start-Sleep -Seconds 10
}

Set-Location -LiteralPath $root
"frozen_test=$(Get-Date -Format o)" |
    Add-Content -LiteralPath $statusPath -Encoding utf8
& python.exe val.py `
    --weights $weightsPath `
    --data data/drowning_10k_multisource_v6_replay_x3.yaml `
    --task test `
    --img 640 `
    --batch-size 16 `
    --device 0 `
    --workers 2 `
    --project runs/drowning_v6_domain_replay_true_x2_early7e_test `
    --name frozen_best_seed0 `
    --exist-ok
if ($LASTEXITCODE -ne 0) {
    throw "v6 frozen test failed with exit code $LASTEXITCODE"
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
    --project runs/drowning_v6_domain_replay_true_x2_early7e_test `
    --name external_best_seed0 `
    --exist-ok
if ($LASTEXITCODE -ne 0) {
    throw "v6 external test failed with exit code $LASTEXITCODE"
}

"completed=$(Get-Date -Format o)" |
    Add-Content -LiteralPath $statusPath -Encoding utf8
