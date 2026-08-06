param(
    [int]$UpstreamPid = 3780
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$report = Join-Path $root "reports\submission_pipeline"
New-Item -ItemType Directory -Force -Path $report | Out-Null

"[$(Get-Date -Format o)] WAIT upstream_pid=$UpstreamPid" |
    Set-Content -Encoding utf8 (Join-Path $report "timeline.log")
$upstream = Get-Process -Id $UpstreamPid -ErrorAction SilentlyContinue
if ($upstream) {
    Wait-Process -Id $UpstreamPid
}

$upstreamStatus = Join-Path $root "reports\final_multiseed_training\status.txt"
if (-not (Test-Path -LiteralPath $upstreamStatus) -or
    (Get-Content -Raw -LiteralPath $upstreamStatus) -notmatch "ALL REQUESTED SEEDS COMPLETE") {
    throw "Upstream YOLOv5s pipeline did not complete successfully."
}

"[$(Get-Date -Format o)] START yolov5n_baselines" |
    Add-Content -Encoding utf8 (Join-Path $report "timeline.log")
& (Join-Path $PSScriptRoot "run_final_yolov5n_baseline.ps1")
"[$(Get-Date -Format o)] COMPLETE yolov5n_baselines" |
    Add-Content -Encoding utf8 (Join-Path $report "timeline.log")

"[$(Get-Date -Format o)] START locked_confirmatory_evaluation" |
    Add-Content -Encoding utf8 (Join-Path $report "timeline.log")
& (Join-Path $PSScriptRoot "run_locked_confirmatory_evaluation.ps1")
"[$(Get-Date -Format o)] COMPLETE locked_confirmatory_evaluation" |
    Add-Content -Encoding utf8 (Join-Path $report "timeline.log")

"[$(Get-Date -Format o)] START locked_statistics" |
    Add-Content -Encoding utf8 (Join-Path $report "timeline.log")
& python scripts/summarize_locked_confirmatory_results.py
if ($LASTEXITCODE -ne 0) {
    throw "Locked statistics failed with exit code $LASTEXITCODE"
}
"[$(Get-Date -Format o)] COMPLETE locked_statistics" |
    Add-Content -Encoding utf8 (Join-Path $report "timeline.log")

"[$(Get-Date -Format o)] SUBMISSION EXPERIMENT PIPELINE COMPLETE" |
    Set-Content -Encoding utf8 (Join-Path $report "status.txt")

