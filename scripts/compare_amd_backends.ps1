[CmdletBinding()]
param(
    [string]$Clip = 'test/teatsofsteel/04_1a_4k_24fps_rec709_prores4444.mov',
    [ValidateRange(1, 2147483647)][int]$Frames = 8,
    [ValidateRange(1, 2147483647)][int]$Window = 2,
    [string]$OutputDir = 'out-review',
    [string]$Bundle,
    [string]$HintFirstFrame,
    [string]$MigraphxBin = 'tmp/migraphx-10/bin',
    [string]$RocmBin = 'tmp/rocm-venv/Lib/site-packages/_rocm_sdk_core/bin',
    [switch]$AllFrames,
    [switch]$Interactive,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $runnerArgs = @(
        $Clip, '--backends', 'rocm', 'migraphx', 'iron',
        '--window', "$Window", '--output-dir', $OutputDir,
        '--migraphx-bin', $MigraphxBin, '--rocm-bin', $RocmBin
    )

    # TheRock's split wheels keep additional DLLs next to the core SDK package.
    $sdkCore = if (Test-Path -LiteralPath $RocmBin -PathType Container) {
        (Get-Item -LiteralPath $RocmBin).Parent
    }
    if ($sdkCore -and $sdkCore.Name -eq '_rocm_sdk_core') {
        foreach ($package in (Get-ChildItem -LiteralPath $sdkCore.Parent.FullName -Directory -Filter '_rocm_sdk_*')) {
            $bin = Join-Path $package.FullName 'bin'
            if ($package.FullName -ne $sdkCore.FullName -and (Test-Path -LiteralPath $bin -PathType Container)) {
                $runnerArgs += @('--rocm-extra-bin', $bin)
            }
        }
    }
    if ($Bundle) { $runnerArgs += @('--bundle', $Bundle) }
    if ($HintFirstFrame) { $runnerArgs += @('--hint-first-frame', $HintFirstFrame) }
    if ($AllFrames) { $runnerArgs += '--all-frames' } else { $runnerArgs += @('--num-frames', "$Frames") }
    if ($DryRun) { $runnerArgs += '--dry-run' }
    if ($Interactive) { $runnerArgs += '--interactive' }

    & uv run scripts/test_onnx_video.py @runnerArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
