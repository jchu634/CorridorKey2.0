$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    if (Test-Path "$RepoRoot\tmp\iron-env.ps1") {
        . "$RepoRoot\tmp\iron-env.ps1"
    }
    New-Item -ItemType Directory -Force -Path "$RepoRoot\tmp" | Out-Null
    & cl /O2 /arch:AVX512 /openmp /LD /EHsc "/Fo:$RepoRoot\tmp\npu_ops.obj" "/Fe:$RepoRoot\corridorkey\npu_ops.dll" "$RepoRoot\corridorkey\npu_ops.cpp"
    if ($LASTEXITCODE -ne 0) {
        throw "cl.exe failed with exit code $LASTEXITCODE"
    }
    Write-Host "Built $RepoRoot\corridorkey\npu_ops.dll"
} finally {
    Pop-Location
}
