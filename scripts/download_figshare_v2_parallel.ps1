$ErrorActionPreference = "Stop"

$sourceUrl = "https://ndownloader.figshare.com/files/56039351"
$expectedSize = 1600698646L
$expectedMd5 = "3b8233ebe08cee0658b0852d8af0ee41"
$segmentCount = 8
$outputDirectory = "C:\Users\Lenovo\Desktop\drowning-detection\datasets\_sources\figshare_underwater_drowning_v2"
$outputPath = Join-Path $outputDirectory "datasets.zip"
$statusPath = Join-Path $outputDirectory "parallel_download_status.txt"

New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null

$segmentSize = [int64][Math]::Ceiling($expectedSize / [double]$segmentCount)
$processes = @()

"started=$(Get-Date -Format o);segments=$segmentCount;expected_size=$expectedSize" |
    Set-Content -LiteralPath $statusPath -Encoding utf8

for ($index = 0; $index -lt $segmentCount; $index++) {
    $start = [int64]$index * $segmentSize
    $end = [Math]::Min($expectedSize - 1, $start + $segmentSize - 1)
    $expectedPartSize = $end - $start + 1
    $partPath = Join-Path $outputDirectory ("datasets.zip.part{0:D2}" -f $index)
    $stderrPath = Join-Path $outputDirectory ("datasets.zip.part{0:D2}.log" -f $index)

    if ((Test-Path -LiteralPath $partPath) -and
        ((Get-Item -LiteralPath $partPath).Length -eq $expectedPartSize)) {
        "segment=$index;state=already_complete;bytes=$expectedPartSize" |
            Add-Content -LiteralPath $statusPath -Encoding utf8
        continue
    }

    $arguments = @(
        "-L",
        "--fail",
        "--retry", "12",
        "--retry-delay", "3",
        "--range", "$start-$end",
        "--output", $partPath,
        $sourceUrl
    )

    $process = Start-Process `
        -FilePath "curl.exe" `
        -ArgumentList $arguments `
        -WorkingDirectory $outputDirectory `
        -RedirectStandardError $stderrPath `
        -WindowStyle Hidden `
        -PassThru

    $processes += [PSCustomObject]@{
        Index = $index
        Process = $process
        PartPath = $partPath
        ExpectedSize = $expectedPartSize
    }
}

while (($processes | Where-Object { -not $_.Process.HasExited }).Count -gt 0) {
    $downloaded = 0L
    foreach ($entry in $processes) {
        if (Test-Path -LiteralPath $entry.PartPath) {
            $downloaded += (Get-Item -LiteralPath $entry.PartPath).Length
        }
    }
    $percent = [Math]::Round(100.0 * $downloaded / $expectedSize, 2)
    "progress=$(Get-Date -Format o);downloaded=$downloaded;percent=$percent" |
        Add-Content -LiteralPath $statusPath -Encoding utf8
    Start-Sleep -Seconds 10
}

foreach ($entry in $processes) {
    $entry.Process.WaitForExit()
    $actualPartSize = 0L
    if (Test-Path -LiteralPath $entry.PartPath) {
        $actualPartSize = (Get-Item -LiteralPath $entry.PartPath).Length
    }
    if (
        $entry.Process.ExitCode -ne 0 -and
        $actualPartSize -ne $entry.ExpectedSize
    ) {
        throw "Segment $($entry.Index) failed with exit code $($entry.Process.ExitCode)."
    }
}

for ($index = 0; $index -lt $segmentCount; $index++) {
    $start = [int64]$index * $segmentSize
    $end = [Math]::Min($expectedSize - 1, $start + $segmentSize - 1)
    $expectedPartSize = $end - $start + 1
    $partPath = Join-Path $outputDirectory ("datasets.zip.part{0:D2}" -f $index)
    $actualPartSize = (Get-Item -LiteralPath $partPath).Length
    if ($actualPartSize -ne $expectedPartSize) {
        throw "Segment $index has $actualPartSize bytes; expected $expectedPartSize."
    }
}

$output = [System.IO.File]::Create($outputPath)
try {
    for ($index = 0; $index -lt $segmentCount; $index++) {
        $partPath = Join-Path $outputDirectory ("datasets.zip.part{0:D2}" -f $index)
        $input = [System.IO.File]::OpenRead($partPath)
        try {
            $input.CopyTo($output)
        }
        finally {
            $input.Dispose()
        }
    }
}
finally {
    $output.Dispose()
}

$actualSize = (Get-Item -LiteralPath $outputPath).Length
if ($actualSize -ne $expectedSize) {
    throw "Combined file has $actualSize bytes; expected $expectedSize."
}

$actualMd5 = (Get-FileHash -LiteralPath $outputPath -Algorithm MD5).Hash.ToLowerInvariant()
if ($actualMd5 -ne $expectedMd5) {
    throw "MD5 mismatch: expected $expectedMd5, got $actualMd5."
}

"completed=$(Get-Date -Format o);bytes=$actualSize;md5=$actualMd5" |
    Add-Content -LiteralPath $statusPath -Encoding utf8
