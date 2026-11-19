# Build MIGraphX on native Windows with TheRock

This guide records the build used for CorridorKey on Windows 11 x64 with a Radeon 8060S (`gfx1151`). It uses TheRock ROCm 10.2.0 and MIGraphX 2.19 at `c15cdc4356cf9ecf01c255258c8cbf8a17806e63`. The resulting C API and HIPRTC driver passed a GPU ONNX MatMul test and rendered a four-frame CorridorKey clip. [AMD ROCm installation](https://rocm.docs.amd.com/en/latest/install/rocm.html?fam=ryzen&w=compute&os=windows&i=pip&gfx=gfx1151&gpu=amd-ryzen-ai-max-395&windows-ver=11) · [AMD's draft Windows build guide](https://github.com/ROCm/AMDMIGraphX/pull/4563)

## Install the SDK and build dependencies

Open **Developer PowerShell for VS 2022** with the x64 C++ toolchain and Windows SDK. Have Git, CMake 3.x, Ninja, `uv`, and an existing vcpkg checkout on hand. Run these commands from the CorridorKey repository root. Replace the example vcpkg path with your checkout.

```powershell
uv venv tmp/rocm-venv --python 3.12
$rocmPython = (Resolve-Path tmp/rocm-venv/Scripts/python.exe).Path
uv pip install --python $rocmPython --index-url https://stable.repo.amd.com/rocm/whl-next/ `
  'rocm[libraries,devel,device-gfx1151]==10.2.0'
uv pip install --python $rocmPython 'cget==0.2.1'
$sdk = (Resolve-Path tmp/rocm-venv/Scripts/rocm-sdk.exe).Path
& $sdk init
& $sdk test
$rocmRoot = & $sdk path --root
$rocmBin = & $sdk path --bin
$env:ROCM_PATH = $rocmRoot
$env:HIP_PATH = $rocmRoot
$env:HIP_DEVICE_LIB_PATH = Join-Path $rocmRoot 'lib/llvm/amdgcn/bitcode'

$vcpkg = 'D:/vcpkg'
& "$vcpkg/vcpkg.exe" install protobuf:x64-windows
$vcpkgPrefix = "$vcpkg/installed/x64-windows"
$env:Path = "$rocmBin;$vcpkgPrefix/bin;$env:Path"

$cget = (Resolve-Path tmp/rocm-venv/Scripts/cget.exe).Path
$deps = Join-Path (Resolve-Path tmp).Path 'migraphx-deps'
& $cget -p $deps init
& $cget -p $deps install 'ROCm/rocm-cmake@6a7c5b73b8882c74f8f7060e2633f230dabb7b63'
& $cget -p $deps install 'nlohmann/json@v3.12.0' -DJSON_BuildTests=OFF -DJSON_Install=ON
& $cget -p $deps install 'msgpack/msgpack-c@cpp-3.3.0' `
  -DMSGPACK_BUILD_TESTS=OFF -DMSGPACK_BUILD_EXAMPLES=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5

curl.exe -fLsS https://sqlite.org/2025/sqlite-amalgamation-3500400.zip -o tmp/sqlite-3500400.zip
Expand-Archive -LiteralPath tmp/sqlite-3500400.zip -DestinationPath tmp/sqlite-build
$sqlite = (Resolve-Path tmp/sqlite-build/sqlite-amalgamation-3500400).Path
cl.exe /nologo /c /O2 /MD "$sqlite/sqlite3.c" "/Fo$sqlite/sqlite3.obj"
lib.exe /nologo "/OUT:$sqlite/sqlite3.lib" "$sqlite/sqlite3.obj"
```

The tested vcpkg installation supplied Protobuf 29.5 and its matching Abseil. Keep `protoc`, the headers, the import libraries, and the DLLs in that same dependency set. The separate nlohmann/json package supplies the `.natvis` file referenced by its CMake target. The pinned `rocm-cmake` supplies `rocm_add_version_resource`.

## Configure and build the C API

```powershell
git clone https://github.com/ROCm/AMDMIGraphX.git tmp/migraphx-src
git -C tmp/migraphx-src checkout --detach c15cdc4356cf9ecf01c255258c8cbf8a17806e63

$cmakeArgs = @(
  '-S', 'tmp/migraphx-src', '-B', 'tmp/migraphx-10', '-G', 'Ninja'
  '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_TESTING=OFF'
  "-DCMAKE_C_COMPILER=$rocmRoot/lib/llvm/bin/clang.exe"
  "-DCMAKE_CXX_COMPILER=$rocmRoot/lib/llvm/bin/clang++.exe"
  "-DCMAKE_PREFIX_PATH=$rocmRoot;$deps"
  "-DROCmCMakeBuildTools_DIR=$deps/share/rocmcmakebuildtools/cmake"
  "-Dnlohmann_json_DIR=$deps/share/cmake/nlohmann_json"
  "-Dprotobuf_DIR=$vcpkgPrefix/share/protobuf"
  "-Dabsl_DIR=$vcpkgPrefix/share/absl"
  "-Dutf8_range_DIR=$vcpkgPrefix/share/utf8_range"
  "-DSQLite3_INCLUDE_DIR=$sqlite"
  "-DSQLite3_LIBRARY=$sqlite/sqlite3.lib"
  '-DGPU_TARGETS=gfx1151', '-DMIGRAPHX_ENABLE_ONNX=ON'
  '-DMIGRAPHX_ENABLE_PYTHON=OFF', '-DMIGRAPHX_ENABLE_TENSORFLOW=OFF'
  '-DMIGRAPHX_ENABLE_MLIR=OFF', '-DMIGRAPHX_USE_EIGEN=OFF'
  '-DMIGRAPHX_USE_MIOPEN=ON'
)
cmake @cmakeArgs
cmake --build tmp/migraphx-10 --parallel --target migraphx_c migraphx-hiprtc-driver
```

On the tested machine, Clang and the vcpkg Protobuf DLL used different mangled names for `RepeatedPtrFieldBase::InternalSwap`. If you see that exact linker error with Protobuf 29.5, add the following to `tmp/migraphx-src/src/onnx/CMakeLists.txt` after the `migraphx_onnx` target is defined. Then rerun configure and build. This is the CMake equivalent of the link option used in the verified local build. Building Protobuf and Abseil with the same compiler as MIGraphX is another route.

```cmake
target_link_options(migraphx_onnx PRIVATE
  "LINKER:/alternatename:__imp_?InternalSwap@RepeatedPtrFieldBase@internal@protobuf@google@@QEAAXPEIAV1234@@Z=__imp_?InternalSwap@RepeatedPtrFieldBase@internal@protobuf@google@@QEAAXPEAV1234@@Z")
```

## Deploy and verify

```powershell
$migraphxBin = (Resolve-Path tmp/migraphx-10/bin).Path
Copy-Item -LiteralPath "$vcpkgPrefix/bin/libprotobuf.dll", "$vcpkgPrefix/bin/abseil_dll.dll" `
  -Destination $migraphxBin
$env:Path = "$migraphxBin;$rocmBin;$env:Path"
Get-Item "$migraphxBin/migraphx_c.dll", "$migraphxBin/migraphx_gpu.dll", `
  "$migraphxBin/migraphx_onnx.dll", "$migraphxBin/migraphx-hiprtc-driver.exe"
```

Keep the generated DLLs and HIPRTC driver together. Pass `$migraphxBin` and `$rocmBin` to the [CorridorKey inference command](onnx-windows.md#export-and-run) and run the test clip to verify GPU execution.
