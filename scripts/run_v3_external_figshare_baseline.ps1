$ErrorActionPreference = "Stop"

$root = "C:\Users\Lenovo\Desktop\drowning-detection"
$dependencyStatus = Join-Path $root "reports\drowning_figshare_v5\test_status.txt"
$statusPath = Join-Path $root "reports\drowning_figshare_v5\v3_external_status.txt"
$weightsPath = Join-Path $root "runs\data_expansion_wang_quality_v3_100e\yolov5s_default_seed0\weights\best.pt"
$deadline = (Get-Date).AddHours(3)

"waiting=$(Get-Date -Format o)" | Set-Content -LiteralPath $statusPath -Encoding utf8
while ($true) {
    if (
        (Test-Path -LiteralPath $dependencyStatus) -and
        (Select-String -LiteralPath $dependencyStatus -Pattern "^completed=" -Quiet)
    ) {
        break
    }
    if ((Get-Date) -gt $deadline) {
        throw "Timed out waiting for v5 tests."
    }
    Start-Sleep -Seconds 10
}

Set-Location -LiteralPath $root
"testing=$(Get-Date -Format o)" | Add-Content -LiteralPath $statusPath -Encoding utf8
& python.exe val.py `
    --weights $weightsPath `
    --data data/drowning_2k_plus_figshare_underwater_v5_external.yaml `
    --task test `
    --img 640 `
    --batch-size 16 `
    --device 0 `
    --workers 2 `
    --project runs/figshare_underwater_v5_external_baseline `
    --name v3_best_seed0 `
    --exist-ok
if ($LASTEXITCODE -ne 0) {
    throw "v3 external baseline failed with exit code $LASTEXITCODE"
}

"completed=$(Get-Date -Format o)" | Add-Content -LiteralPath $statusPath -Encoding utf8
