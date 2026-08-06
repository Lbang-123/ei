$ErrorActionPreference = "Stop"

$sourceUrl = "https://ndownloader.figshare.com/files/56039351"
$outputDirectory = "C:\Users\Lenovo\Desktop\drowning-detection\datasets\_sources\figshare_underwater_drowning_v2"
$outputPath = Join-Path $outputDirectory "datasets.zip"
$statusPath = Join-Path $outputDirectory "download_status.txt"

New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null

"started=$(Get-Date -Format o)" | Set-Content -LiteralPath $statusPath -Encoding utf8
& curl.exe `
    -L `
    --fail `
    --retry 12 `
    --retry-delay 5 `
    --continue-at - `
    --output $outputPath `
    $sourceUrl

if ($LASTEXITCODE -ne 0) {
    "failed=$(Get-Date -Format o);exit_code=$LASTEXITCODE" |
        Add-Content -LiteralPath $statusPath -Encoding utf8
    exit $LASTEXITCODE
}

"completed=$(Get-Date -Format o)" |
    Add-Content -LiteralPath $statusPath -Encoding utf8
