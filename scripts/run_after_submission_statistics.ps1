param(
    [int]$UpstreamPid = 29352
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$report = Join-Path $root "reports\submission_postprocess"
New-Item -ItemType Directory -Force -Path $report | Out-Null
$timeline = Join-Path $report "timeline.log"

"[$(Get-Date -Format o)] WAIT submission_pipeline_pid=$UpstreamPid" |
    Set-Content -Encoding utf8 $timeline
$upstream = Get-Process -Id $UpstreamPid -ErrorAction SilentlyContinue
if ($upstream) {
    Wait-Process -Id $UpstreamPid
}

$upstreamStatus = Join-Path $root "reports\submission_pipeline\status.txt"
if (-not (Test-Path -LiteralPath $upstreamStatus) -or
    (Get-Content -Raw -LiteralPath $upstreamStatus) -notmatch "SUBMISSION EXPERIMENT PIPELINE COMPLETE") {
    throw "Submission experiment pipeline did not complete successfully."
}

"[$(Get-Date -Format o)] START submission_result_tables" |
    Add-Content -Encoding utf8 $timeline
& python scripts/build_submission_results.py
if ($LASTEXITCODE -ne 0) {
    throw "Submission result table generation failed with exit code $LASTEXITCODE"
}
"[$(Get-Date -Format o)] COMPLETE submission_result_tables" |
    Add-Content -Encoding utf8 $timeline

"[$(Get-Date -Format o)] START failure_review" |
    Add-Content -Encoding utf8 $timeline
& python scripts/build_locked_failure_review.py
if ($LASTEXITCODE -ne 0) {
    throw "Failure review generation failed with exit code $LASTEXITCODE"
}
"[$(Get-Date -Format o)] COMPLETE failure_review" |
    Add-Content -Encoding utf8 $timeline

"[$(Get-Date -Format o)] SUBMISSION POSTPROCESS COMPLETE" |
    Set-Content -Encoding utf8 (Join-Path $report "status.txt")

