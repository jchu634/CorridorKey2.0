[CmdletBinding()]
param([Parameter(Mandatory)][string]$OrtInclude)

$ErrorActionPreference = 'Stop'
$include = (Resolve-Path -LiteralPath $OrtInclude).Path
if (-not (Test-Path -LiteralPath (Join-Path $include 'onnxruntime_c_api.h'))) {
    throw 'Pass the include directory from the ONNX Runtime C/C++ SDK.'
}
$root = Split-Path $PSScriptRoot -Parent
$build = (New-Item -ItemType Directory -Force (Join-Path $root 'tmp')).FullName
$source = Join-Path $root 'corridorkey/iron_ort.cpp'
$object = Join-Path $build 'iron_ort.obj'
$library = Join-Path $build 'iron_ort.dll'

& cl.exe /nologo /std:c++17 /O2 /EHsc /LD "/I$include" "/Fo$object" $source /link "/OUT:$library" "/IMPLIB:$build/iron_ort.lib"
if ($LASTEXITCODE -ne 0) { throw "IRON ORT adapter build failed with exit code $LASTEXITCODE." }
