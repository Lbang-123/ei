$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$project = Join-Path $root "runs\drowning_v7_fixed_comparison_20260727"
$report = Join-Path $root "reports\drowning_v7_fixed_comparison_20260727"
$status = Join-Path $report "status.txt"

if (Test-Path -LiteralPath $status) {
    throw "Fixed comparison already completed; refusing to overwrite."
}
New-Item -ItemType Directory -Force -Path $report | Out-Null

$models = [ordered]@{
    v6 = "runs/drowning_v6_final/weights/balanced_alpha_0.35.pt"
    v7 = "runs/drowning_v7_final/weights/balanced_alpha_0.35_seed0.pt"
}
$datasets = [ordered]@{
    val = @("data/drowning_10k_multisource_v7_replay.yaml", "val")
    test = @("data/drowning_10k_multisource_v7_replay.yaml", "test")
    external = @("data/drowning_10k_multisource_v6_external.yaml", "test")
    locked = @("data/drowning_locked_confirmatory_target_v1.yaml", "test")
}

foreach ($modelName in $models.Keys) {
    foreach ($datasetName in $datasets.Keys) {
        $runName = "${modelName}_${datasetName}"
        $runPath = Join-Path $project $runName
        if (Test-Path -LiteralPath $runPath) {
            $files = @(Get-ChildItem -LiteralPath $runPath -Recurse -File)
            if ($files.Count -gt 0) {
                throw "Result directory is not empty: $runPath"
            }
        }

        $data = $datasets[$datasetName][0]
        $task = $datasets[$datasetName][1]
        $log = Join-Path $report "${runName}.log"
        "[$(Get-Date -Format o)] START $runName" | Tee-Object -FilePath $log
        $previousPreference = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & python val.py `
            --data $data `
            --weights $models[$modelName] `
            --batch-size 16 `
            --imgsz 640 `
            --conf-thres 0.001 `
            --iou-thres 0.60 `
            --task $task `
            --device 0 `
            --workers 2 `
            --verbose `
            --save-txt `
            --save-conf `
            --project $project `
            --name $runName `
            --exist-ok 2>&1 | Tee-Object -FilePath $log -Append
        $exitCode = $LASTEXITCODE
        $ErrorActionPreference = $previousPreference
        if ($exitCode -ne 0) {
            throw "$runName failed with exit code $exitCode"
        }
        "[$(Get-Date -Format o)] COMPLETE $runName" |
            Tee-Object -FilePath $log -Append
    }
}

"[$(Get-Date -Format o)] ALL EIGHT FIXED COMPARISONS COMPLETE" |
    Set-Content -Encoding utf8 -LiteralPath $status
