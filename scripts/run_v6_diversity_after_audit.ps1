$ErrorActionPreference = "Stop"

$root = "C:\Users\Lenovo\Desktop\drowning-detection"
$pipelineStatus = Join-Path $root "reports\drowning_v6_pipeline_status.txt"
$statusPath = Join-Path $root "reports\drowning_10k_multisource_v6_train_diversity_status.txt"
$summaryPath = Join-Path $root "reports\drowning_10k_multisource_v6_train_diversity\summary.json"
$deadline = (Get-Date).AddHours(3)

"waiting=$(Get-Date -Format o)" | Set-Content -LiteralPath $statusPath -Encoding utf8

while ($true) {
    if (
        (Test-Path -LiteralPath $pipelineStatus) -and
        (Select-String -LiteralPath $pipelineStatus -Pattern "^completed=" -Quiet)
    ) {
        break
    }
    if ((Get-Date) -gt $deadline) {
        throw "Timed out waiting for the v6 cross-split audit."
    }
    Start-Sleep -Seconds 10
}

"auditing=$(Get-Date -Format o)" | Add-Content -LiteralPath $statusPath -Encoding utf8
if (-not (Test-Path -LiteralPath $summaryPath)) {
    Set-Location -LiteralPath $root
    & python.exe scripts/audit_train_diversity.py `
        --dataset datasets/drowning_10k_multisource_v6 `
        --output-dir reports/drowning_10k_multisource_v6_train_diversity `
        --threshold 6 `
        --target-prefix wang2628_
    if ($LASTEXITCODE -ne 0) {
        throw "audit_train_diversity.py failed with exit code $LASTEXITCODE"
    }
}

"completed=$(Get-Date -Format o)" | Add-Content -LiteralPath $statusPath -Encoding utf8
