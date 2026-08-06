$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$project = Join-Path $root "runs\drowning_v7_gap_round3_val_screen"
$report = Join-Path $root "reports\drowning_v7_gap_round3_val_screen"
$status = Join-Path $report "status.txt"
if (Test-Path -LiteralPath $status) {
    throw "Gap round-3 val screen already completed; refusing to overwrite."
}
New-Item -ItemType Directory -Force -Path $report | Out-Null

$models = [ordered]@{
    epoch0 = "runs/drowning_v7_gap_round3_ft3e_x10/yolov5s_from_v7best_seed0/weights/epoch0.pt"
    epoch1 = "runs/drowning_v7_gap_round3_ft3e_x10/yolov5s_from_v7best_seed0/weights/epoch1.pt"
}

foreach ($modelName in $models.Keys) {
    $runName = "${modelName}_val"
    $log = Join-Path $report "${runName}.log"
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python val.py `
        --data data/drowning_10k_multisource_v7_replay.yaml `
        --weights $models[$modelName] `
        --batch-size 16 `
        --imgsz 640 `
        --conf-thres 0.001 `
        --iou-thres 0.60 `
        --task val `
        --device 0 `
        --workers 2 `
        --verbose `
        --save-txt `
        --save-conf `
        --project $project `
        --name $runName `
        --exist-ok 2>&1 | Tee-Object -FilePath $log
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $previousPreference
    if ($exitCode -ne 0) {
        throw "Validation $modelName failed with exit code $exitCode"
    }
}

"[$(Get-Date -Format o)] BOTH GAP ROUND-3 VAL CHECKPOINTS COMPLETE" |
    Set-Content -Encoding utf8 -LiteralPath $status
