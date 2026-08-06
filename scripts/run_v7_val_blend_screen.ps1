$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$report = Join-Path $root "reports\drowning_v7_val_blend_screen"
$project = Join-Path $root "runs\drowning_v7_val_blend_screen"
$weightsDir = Join-Path $project "weights"
$status = Join-Path $report "status.txt"
if (Test-Path -LiteralPath $status) {
    throw "Blend screen already completed; refusing to overwrite."
}
New-Item -ItemType Directory -Force -Path $report, $weightsDir | Out-Null

$base = "runs/drowning_v6_final/weights/balanced_alpha_0.35.pt"
$target = "runs/drowning_v7_final/weights/balanced_alpha_0.35_seed0.pt"
$alphas = @(0.25, 0.50, 0.75)

foreach ($alpha in $alphas) {
    $tag = $alpha.ToString("0.00").Replace(".", "_")
    $weight = Join-Path $weightsDir "v6_to_v7_alpha_${tag}.pt"
    & python scripts/blend_yolov5_checkpoints.py `
        --base $base `
        --target $target `
        --alpha $alpha `
        --output $weight
    if ($LASTEXITCODE -ne 0) {
        throw "Blend alpha=$alpha failed"
    }

    $name = "alpha_${tag}_val"
    $log = Join-Path $report "$name.log"
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python val.py `
        --data data/drowning_10k_multisource_v7_replay.yaml `
        --weights $weight `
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
        --name $name `
        --exist-ok 2>&1 | Tee-Object -FilePath $log
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $previousPreference
    if ($exitCode -ne 0) {
        throw "Validation alpha=$alpha failed with exit code $exitCode"
    }
}

"[$(Get-Date -Format o)] ALL THREE VAL BLENDS COMPLETE" |
    Set-Content -Encoding utf8 -LiteralPath $status
