$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        $vsPaths = @(
            'C:\Program Files\Microsoft Visual Studio\2022\Enterprise\Common7\Tools\Launch-VsDevShell.ps1',
            'C:\Program Files\Microsoft Visual Studio\2022\Professional\Common7\Tools\Launch-VsDevShell.ps1',
            'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\Launch-VsDevShell.ps1',
            'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\Launch-VsDevShell.ps1'
        )
        $vs = $vsPaths | Where-Object { Test-Path $_ } | Select-Object -First 1
        if (-not $vs) { throw "Visual Studio 2022 Developer PowerShell not found." }
        & $vs -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
    }

    $XrtRoot = (Resolve-Path 'tmp\xrt_sdk\xrt').Path
    $XrtInc = Join-Path $XrtRoot 'include'
    $XrtLib = Join-Path $XrtRoot 'lib\xrt_coreutil.lib'
    $Src = (Resolve-Path 'corridorkey\npu_xrt.cpp').Path
    $OutDll = Join-Path (Resolve-Path 'corridorkey').Path 'npu_xrt.dll'
    $ObjDir = Join-Path (Resolve-Path 'tmp').Path 'npu_xrt_obj'
    New-Item -ItemType Directory -Path $ObjDir -Force | Out-Null

    Write-Host "Building $OutDll..."
    & cl.exe /nologo /O2 /EHsc /std:c++17 /Zc:__cplusplus /MD /LD `
        "/I$XrtInc" `
        "/Fo$ObjDir\" `
        "/Fe$OutDll" `
        $Src `
        $XrtLib
    if ($LASTEXITCODE -ne 0) {
        throw "cl.exe failed with exit code $LASTEXITCODE"
    }
    Write-Host "Built $OutDll successfully."
}
finally {
    Pop-Location
}
