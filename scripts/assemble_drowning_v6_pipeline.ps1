$ErrorActionPreference = "Stop"

$root = "C:\Users\Lenovo\Desktop\drowning-detection"
$figshareRoot = Join-Path $root "datasets\_sources\figshare_underwater_drowning_v2"
$figshareStatus = Join-Path $figshareRoot "parallel_download_status.txt"
$figshareArchive = Join-Path $figshareRoot "datasets.zip"
$figshareExtracted = Join-Path $figshareRoot "extracted"
$wangRoot = Join-Path $root "datasets\_sources\wang_kaikai_balanced_2628"
$wangManifest = Join-Path $wangRoot "source_manifest.csv"
$pipelineStatus = Join-Path $root "reports\drowning_v6_pipeline_status.txt"
$v5Root = Join-Path $root "datasets\drowning_2k_plus_figshare_underwater_v5"
$v6Root = Join-Path $root "datasets\drowning_10k_multisource_v6"
$auditRoot = Join-Path $root "reports\drowning_10k_multisource_v6_audit"

New-Item -ItemType Directory -Path (Split-Path $pipelineStatus) -Force | Out-Null
"started=$(Get-Date -Format o)" | Set-Content -LiteralPath $pipelineStatus -Encoding utf8

while ($true) {
    if (Test-Path -LiteralPath $figshareStatus) {
        $completed = Select-String -LiteralPath $figshareStatus -Pattern "^completed=" -Quiet
        if ($completed) {
            break
        }
    }
    Start-Sleep -Seconds 10
}

"figshare_download_verified=$(Get-Date -Format o)" |
    Add-Content -LiteralPath $pipelineStatus -Encoding utf8

if (-not (Test-Path -LiteralPath $figshareExtracted)) {
    Expand-Archive -LiteralPath $figshareArchive -DestinationPath $figshareExtracted
}
"figshare_extracted=$(Get-Date -Format o)" |
    Add-Content -LiteralPath $pipelineStatus -Encoding utf8

if (-not (Test-Path -LiteralPath $v5Root)) {
    & python.exe (Join-Path $root "scripts\build_figshare_underwater_v5.py")
    if ($LASTEXITCODE -ne 0) {
        throw "build_figshare_underwater_v5.py failed with exit code $LASTEXITCODE"
    }
}
"v5_built=$(Get-Date -Format o)" |
    Add-Content -LiteralPath $pipelineStatus -Encoding utf8

while (-not (Test-Path -LiteralPath $wangManifest)) {
    Start-Sleep -Seconds 10
}
"wang_download_verified=$(Get-Date -Format o)" |
    Add-Content -LiteralPath $pipelineStatus -Encoding utf8

if (-not (Test-Path -LiteralPath $v6Root)) {
    & python.exe (Join-Path $root "scripts\build_wang_balanced_v6.py")
    if ($LASTEXITCODE -ne 0) {
        throw "build_wang_balanced_v6.py failed with exit code $LASTEXITCODE"
    }
}
"v6_built=$(Get-Date -Format o)" |
    Add-Content -LiteralPath $pipelineStatus -Encoding utf8

if (-not (Test-Path -LiteralPath $auditRoot)) {
    & python.exe `
        (Join-Path $root "scripts\audit_dataset.py") `
        --dataset $v6Root `
        --output-dir $auditRoot `
        --near-threshold 6
    if ($LASTEXITCODE -ne 0) {
        throw "audit_dataset.py failed with exit code $LASTEXITCODE"
    }
}

"completed=$(Get-Date -Format o)" |
    Add-Content -LiteralPath $pipelineStatus -Encoding utf8
