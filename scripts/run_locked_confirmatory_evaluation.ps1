$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$trainingStatus = Join-Path $root "reports\final_multiseed_training\status.txt"
$yolov5nStatus = Join-Path $root "reports\final_yolov5n_training\status.txt"
if (-not (Test-Path -LiteralPath $trainingStatus)) {
    throw "Multi-seed training status is missing."
}
if ((Get-Content -Raw -LiteralPath $trainingStatus) -notmatch "ALL REQUESTED SEEDS COMPLETE") {
    throw "Multi-seed training is not complete."
}
if (-not (Test-Path -LiteralPath $yolov5nStatus)) {
    throw "YOLOv5n baseline status is missing."
}
if ((Get-Content -Raw -LiteralPath $yolov5nStatus) -notmatch "ALL YOLOV5N SEEDS COMPLETE") {
    throw "YOLOv5n baseline training is not complete."
}

$project = Join-Path $root "runs\locked_confirmatory_target_v1"
$report = Join-Path $root "reports\locked_confirmatory_evaluation"
$status = Join-Path $report "status.txt"
if (Test-Path -LiteralPath $status) {
    throw "Confirmatory evaluation status already exists; do not rerun or overwrite."
}

$runs = [ordered]@{
    yolov5n_seed0 = "runs/final_yolov5n_v3_baseline_100e/yolov5n_default_seed0/weights/best.pt"
    yolov5n_seed1 = "runs/final_yolov5n_v3_baseline_100e/yolov5n_default_seed1/weights/best.pt"
    yolov5n_seed2 = "runs/final_yolov5n_v3_baseline_100e/yolov5n_default_seed2/weights/best.pt"
    baseline_seed0 = "runs/data_expansion_wang_quality_v3_100e/yolov5s_default_seed0/weights/best.pt"
    baseline_seed1 = "runs/final_multiseed_v3_baseline_100e/yolov5s_default_seed1/weights/best.pt"
    baseline_seed2 = "runs/final_multiseed_v3_baseline_100e/yolov5s_default_seed2/weights/best.pt"
    figshare_seed0 = "runs/figshare_underwater_v5_replay_x2_20e/yolov5s_from_v3_seed0/weights/best.pt"
    figshare_seed1 = "runs/final_multiseed_v5_20e/yolov5s_from_v3_seed1/weights/best.pt"
    figshare_seed2 = "runs/final_multiseed_v5_20e/yolov5s_from_v3_seed2/weights/best.pt"
    multisource_seed0 = "runs/drowning_v6_domain_replay_true_x2_10e_stream_w2/yolov5s_from_v5_seed0/weights/best.pt"
    multisource_seed1 = "runs/final_multiseed_v6_10e/yolov5s_from_v5_seed1/weights/best.pt"
    multisource_seed2 = "runs/final_multiseed_v6_10e/yolov5s_from_v5_seed2/weights/best.pt"
    proposed_seed0 = "runs/drowning_v6_final/weights/balanced_alpha_0.35.pt"
    proposed_seed1 = "runs/drowning_v6_final/weights/balanced_alpha_0.35_seed1.pt"
    proposed_seed2 = "runs/drowning_v6_final/weights/balanced_alpha_0.35_seed2.pt"
}

foreach ($name in $runs.Keys) {
    $runPath = Join-Path $project $name
    if (Test-Path -LiteralPath $runPath) {
        $existingFiles = @(Get-ChildItem -LiteralPath $runPath -Recurse -File)
        if ($existingFiles.Count -gt 0) {
            throw "Blind result directory already contains files: $runPath"
        }
    }
}

if (-not (Test-Path -LiteralPath (Join-Path $report "checkpoint_freeze.json"))) {
    & python scripts/freeze_final_multiseed_checkpoints.py
    if ($LASTEXITCODE -ne 0) {
        throw "Checkpoint freeze failed with exit code $LASTEXITCODE"
    }
}

foreach ($name in $runs.Keys) {
    $log = Join-Path $report "$name.log"
    "[$(Get-Date -Format o)] START $name" | Tee-Object -FilePath $log
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python val.py `
        --data data/drowning_locked_confirmatory_target_v1.yaml `
        --weights $runs[$name] `
        --batch-size 16 `
        --imgsz 640 `
        --conf-thres 0.001 `
        --iou-thres 0.60 `
        --task test `
        --device 0 `
        --workers 2 `
        --verbose `
        --save-txt `
        --save-conf `
        --project runs/locked_confirmatory_target_v1 `
        --name $name `
        --exist-ok 2>&1 | Tee-Object -FilePath $log -Append
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $previousPreference
    if ($exitCode -ne 0) {
        throw "$name failed with exit code $exitCode"
    }
    "[$(Get-Date -Format o)] COMPLETE $name" | Tee-Object -FilePath $log -Append
}

"[$(Get-Date -Format o)] ALL FIFTEEN LOCKED CONFIRMATORY RUNS COMPLETE" |
    Set-Content -Encoding utf8 -LiteralPath $status
