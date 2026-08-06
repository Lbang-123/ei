param(
    [int[]]$Seeds = @(1, 2)
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$logDir = Join-Path $root "reports\final_multiseed_training"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Invoke-TrainingStep {
    param(
        [string]$Name,
        [string[]]$Arguments
    )

    $logPath = Join-Path $logDir "$Name.log"
    "[$(Get-Date -Format o)] START $Name" | Tee-Object -FilePath $logPath
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python @Arguments 2>&1 | Tee-Object -FilePath $logPath -Append
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $previousPreference
    if ($exitCode -ne 0) {
        throw "$Name failed with exit code $exitCode"
    }
    "[$(Get-Date -Format o)] COMPLETE $Name" | Tee-Object -FilePath $logPath -Append
}

foreach ($seed in $Seeds) {
    $baselineProject = "runs/final_multiseed_v3_baseline_100e"
    $baselineName = "yolov5s_default_seed$seed"
    $baselineBest = "$baselineProject/$baselineName/weights/best.pt"

    Invoke-TrainingStep -Name "seed${seed}_baseline" -Arguments @(
        "train.py",
        "--weights", "weights/yolov5s.pt",
        "--cfg", "models/yolov5s.yaml",
        "--data", "data/drowning_2k_plus_wang_quality_v3.yaml",
        "--hyp", "data/hyps/hyp.scratch-low.yaml",
        "--epochs", "100",
        "--batch-size", "16",
        "--imgsz", "640",
        "--cache", "ram",
        "--device", "0",
        "--workers", "2",
        "--project", $baselineProject,
        "--name", $baselineName,
        "--seed", "$seed",
        "--patience", "100",
        "--save-period", "10"
    )

    $v5Project = "runs/final_multiseed_v5_20e"
    $v5Name = "yolov5s_from_v3_seed$seed"
    $v5Best = "$v5Project/$v5Name/weights/best.pt"

    Invoke-TrainingStep -Name "seed${seed}_v5" -Arguments @(
        "train.py",
        "--weights", $baselineBest,
        "--cfg", "models/yolov5s.yaml",
        "--data", "data/drowning_2k_plus_figshare_underwater_v5_replay_x2.yaml",
        "--hyp", "data/hyps/hyp.dvids-finetune-low.yaml",
        "--epochs", "20",
        "--batch-size", "16",
        "--imgsz", "640",
        "--cache", "ram",
        "--device", "0",
        "--workers", "2",
        "--project", $v5Project,
        "--name", $v5Name,
        "--seed", "$seed",
        "--patience", "20",
        "--exist-ok"
    )

    $v6Project = "runs/final_multiseed_v6_10e"
    $v6Name = "yolov5s_from_v5_seed$seed"
    $v6Best = "$v6Project/$v6Name/weights/best.pt"

    Invoke-TrainingStep -Name "seed${seed}_v6" -Arguments @(
        "train.py",
        "--weights", $v5Best,
        "--cfg", "models/yolov5s.yaml",
        "--data", "data/drowning_10k_multisource_v6_replay_x3.yaml",
        "--hyp", "data/hyps/hyp.dvids-finetune-low.yaml",
        "--epochs", "10",
        "--batch-size", "16",
        "--imgsz", "640",
        "--cache", "val",
        "--device", "0",
        "--workers", "2",
        "--project", $v6Project,
        "--name", $v6Name,
        "--seed", "$seed",
        "--patience", "10",
        "--exist-ok"
    )

    Invoke-TrainingStep -Name "seed${seed}_blend" -Arguments @(
        "scripts/blend_yolov5_checkpoints.py",
        "--base", $baselineBest,
        "--target", $v6Best,
        "--alpha", "0.35",
        "--output", "runs/drowning_v6_final/weights/balanced_alpha_0.35_seed$seed.pt"
    )
}

"[$(Get-Date -Format o)] ALL REQUESTED SEEDS COMPLETE" |
    Set-Content -Encoding utf8 (Join-Path $logDir "status.txt")
