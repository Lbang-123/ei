param(
    [int[]]$Seeds = @(0, 1, 2)
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$upstreamStatus = Join-Path $root "reports\final_multiseed_training\status.txt"
if (-not (Test-Path -LiteralPath $upstreamStatus)) {
    throw "The YOLOv5s multi-seed pipeline must complete first."
}
if ((Get-Content -Raw -LiteralPath $upstreamStatus) -notmatch "ALL REQUESTED SEEDS COMPLETE") {
    throw "The YOLOv5s multi-seed pipeline is incomplete."
}

$logDir = Join-Path $root "reports\final_yolov5n_training"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

foreach ($seed in $Seeds) {
    $name = "yolov5n_default_seed$seed"
    $runPath = Join-Path $root "runs\final_yolov5n_v3_baseline_100e\$name"
    if (Test-Path -LiteralPath $runPath) {
        throw "Refusing to overwrite existing run: $runPath"
    }
    $logPath = Join-Path $logDir "seed${seed}_baseline.log"
    "[$(Get-Date -Format o)] START yolov5n_seed$seed" | Tee-Object -FilePath $logPath
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python train.py `
        --weights weights/yolov5n.pt `
        --cfg models/yolov5n.yaml `
        --data data/drowning_2k_plus_wang_quality_v3.yaml `
        --hyp data/hyps/hyp.scratch-low.yaml `
        --epochs 100 `
        --batch-size 16 `
        --imgsz 640 `
        --cache ram `
        --device 0 `
        --workers 2 `
        --project runs/final_yolov5n_v3_baseline_100e `
        --name $name `
        --seed $seed `
        --patience 100 `
        --save-period 10 2>&1 | Tee-Object -FilePath $logPath -Append
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $previousPreference
    if ($exitCode -ne 0) {
        throw "yolov5n seed $seed failed with exit code $exitCode"
    }
    "[$(Get-Date -Format o)] COMPLETE yolov5n_seed$seed" |
        Tee-Object -FilePath $logPath -Append
}

"[$(Get-Date -Format o)] ALL YOLOV5N SEEDS COMPLETE" |
    Set-Content -Encoding utf8 (Join-Path $logDir "status.txt")

