$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$pipelineReport = Join-Path $root "reports\submission_pipeline"
$postReport = Join-Path $root "reports\submission_postprocess"
New-Item -ItemType Directory -Force -Path $pipelineReport, $postReport | Out-Null
$pipelineTimeline = Join-Path $pipelineReport "timeline.log"
$postTimeline = Join-Path $postReport "timeline.log"

"[$(Get-Date -Format o)] RESUME after checkpoint-freeze repair" |
    Add-Content -Encoding utf8 $pipelineTimeline

"[$(Get-Date -Format o)] START locked_confirmatory_evaluation" |
    Add-Content -Encoding utf8 $pipelineTimeline
& (Join-Path $PSScriptRoot "run_locked_confirmatory_evaluation.ps1")
if ($LASTEXITCODE -ne 0) {
    throw "Locked confirmatory evaluation failed with exit code $LASTEXITCODE"
}
"[$(Get-Date -Format o)] COMPLETE locked_confirmatory_evaluation" |
    Add-Content -Encoding utf8 $pipelineTimeline

"[$(Get-Date -Format o)] START locked_statistics" |
    Add-Content -Encoding utf8 $pipelineTimeline
& python scripts/summarize_locked_confirmatory_results.py
if ($LASTEXITCODE -ne 0) {
    throw "Locked statistics failed with exit code $LASTEXITCODE"
}
"[$(Get-Date -Format o)] COMPLETE locked_statistics" |
    Add-Content -Encoding utf8 $pipelineTimeline
"[$(Get-Date -Format o)] SUBMISSION EXPERIMENT PIPELINE COMPLETE" |
    Set-Content -Encoding utf8 (Join-Path $pipelineReport "status.txt")

"[$(Get-Date -Format o)] START submission_result_tables" |
    Set-Content -Encoding utf8 $postTimeline
& python scripts/build_submission_results.py
if ($LASTEXITCODE -ne 0) {
    throw "Submission result table generation failed with exit code $LASTEXITCODE"
}
"[$(Get-Date -Format o)] COMPLETE submission_result_tables" |
    Add-Content -Encoding utf8 $postTimeline

"[$(Get-Date -Format o)] START failure_review" |
    Add-Content -Encoding utf8 $postTimeline
& python scripts/build_locked_failure_review.py
if ($LASTEXITCODE -ne 0) {
    throw "Failure review generation failed with exit code $LASTEXITCODE"
}
"[$(Get-Date -Format o)] COMPLETE failure_review" |
    Add-Content -Encoding utf8 $postTimeline
"[$(Get-Date -Format o)] SUBMISSION POSTPROCESS COMPLETE" |
    Set-Content -Encoding utf8 (Join-Path $postReport "status.txt")
