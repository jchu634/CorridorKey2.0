# CorridorKey on the Ryzen AI NPU

## Native NPU2 Runtime (`--device npu`, Recommended)

Use `--device npu` to run CorridorKey directly from `weights/corridorkey_v2.safetensors`
on AMD XDNA2 (NPU2, 8-column / 32-core) hardware with **no ONNX export** and arbitrary
resolution / `--hann_chunk` support:

- **Dynamic ATB 128×64×128 BF16 × BFP16ebs8 → BF16 GEMM** (`corridorkey/npu_kernels/atb_mm_bfp_mixed.cc`,
  ~20–23 TFLOPS on NPU2) with persistent pre-packed BFP16 weight slabs in XRT device memory,
  accelerating all major Linear layers, fused SwiGLU MLPs, `PatchifyConv`, `Downsample4`,
  `Upsample4ICNR`, and `Depatchify`.
- **Custom 32-core BFP16ebs8 FlashAttention v4** (`corridorkey/npu_kernels/fast_flash_attn.cc`,
  ~8.1–9.4 TFLOPS on NPU2) for full-spatial (`D=64, 80`), full-3D (`D=96`), and long-sequence
  foundation attentions.
- **Native AVX-512 + OpenMP host library** (`corridorkey/npu_ops.cpp` → `corridorkey/npu_ops.dll`)
  for sub-millisecond BFP16 packing, fused NHWC 7×7 depthwise convs + SwiGLU, single-pass
  Swin2D/3D window+norm+RoPE+gate+unpartition, RMSNorm, `im2col`, and overlap-add depatchify.

Build the AVX-512 host DLL once in a 64-bit Developer PowerShell:

```powershell
.\scripts\build_npu_ops.ps1
```

Then run directly from the checkpoint (or via `scripts/test_onnx_video.py --backends iron`):

```powershell
. .\tmp\iron-env.ps1
python infer.py --input clip.mov --output_dir out-npu --device npu --outputs alpha fg
python scripts/test_onnx_video.py --backends iron --window 2 --stride 1 --num-frames 8
```

---

## Legacy ONNX + IRON Backend (`--onnx_backend iron`)

The legacy `--onnx_backend iron` path remains available for exported ONNX bundles.
IRON runs eligible constant-weight matrix multiplies from C-RADIO, MoGe, RVM, and both
matting stages on the XDNA NPU. The native adapter also fuses eligible long,
unmasked attention in stage 1 and stage 2 on eight-column devices. Online
softmax computes attention in tiles, so the full query-by-key score matrix
never has to reside in host memory. ONNX Runtime runs the remaining operators
on the CPU. The CPU also handles video I/O, hints, recurrent state, and
Hann-window blending.

## Set up the toolchain

The tested configuration is Windows 11 on a Ryzen AI Max+ 395 (Strix Halo),
MLIR-AIE 1.4.5, XRT Windows SDK 2.21.75, and Python 3.13. Set up the NPU
driver, XRT SDK, and Visual Studio using the
[MLIR-AIE native Windows guide](https://xilinx.github.io/mlir-aie/1.4.5/buildHostWinNative/).
Use a 64-bit Developer PowerShell and keep FFmpeg on PATH.

```powershell
git clone --branch v1.4.5 --recurse-submodules https://github.com/Xilinx/mlir-aie.git
Set-Location mlir-aie
py -3.13 .\utils\iron_setup.py --xrt-root C:\Xilinx\XRT
. .\iron_env.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install onnx onnxruntime onnxruntime-extensions "opencv-python>=4.11,<5"
```

Use the activated IRON environment for inference. If your environment lacks
the export dependencies, prepare a bundle separately and pass it with
`--bundle`. For instructions,
follow the export steps in [CorridorKey ONNX on Windows](onnx-windows.md#export-and-run).
The same bundle works with the CPU, MIGraphX, and IRON backends.

### Build the native ONNX Runtime adapter for 4K

The native adapter passes tensor buffers directly between ONNX Runtime and
IRON. The ONNX Runtime Extensions adapter converts each result to a Python
list, which adds substantial time and host memory use for 4K projections.

In the 64-bit Developer PowerShell, extract the
[Microsoft.ML.OnnxRuntime 1.20.1 NuGet package](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.20.1)
and pass its headers to the build script. Use ONNX Runtime 1.20 or newer in
the inference environment.

```powershell
.\scripts\build_iron_ort.ps1 -OrtInclude C:\path\to\package\build\native\include
```

The IRON backend picks up `tmp/iron_ort.dll` automatically. Existing setups
without the DLL continue to use the ONNX Runtime Extensions adapter. The
graph loading log shows the adapter and number of NPU columns in use.
IRON sessions disable ONNX Runtime's CPU allocation arena and memory patterns
to limit retained host memory during 4K matting.
Rebuild the DLL to enable fused attention with existing bundles. The log
lists how many blocks were fused. Set `$env:CORRIDORKEY_IRON_ATTENTION = '0'`
to compare against CPU attention with the same IRON projection settings.

## Check the NPU and render a clip

From the CorridorKey repository root, run the smoke test to compile and
dispatch the IRON GEMM, then run inference with a bundle that matches your
clip's padded dimensions and Hann window length.

```powershell
python scripts/smoke_test_iron.py
python infer.py --input clip.mp4 --output_dir out-iron `
  --onnx_bundle weights/onnx-128x256-t2 --onnx_backend iron `
  --outputs alpha fg
```

The example bundle takes a 256×128 model input and two-frame temporal
windows for smoke testing. In the Stuntworks tests, resizing the source to
228×128 made the performer small enough to disappear from the matte across
all three backends. Use the original plate for matte review and
[export a bundle for its native dimensions](onnx-windows.md#export-for-your-footage-and-compare-with-pytorch-rocm).
A 1920×1080 plate uses a 1920×1152 padded model input.

The first NPU call compiles the design and caches it under
`NPU_CACHE_HOME` (default `~/.npu/cache`). The video comparison runner puts
temporary weights and intermediate files under that run's output directory.
For direct `infer.py` runs, use `--temp_dir` for the video intermediates.
Set `TEMP` and `TMP` before launching Python to choose where graph weights
are staged. Windows paging follows the system pagefile configuration.

Run the same clip with `--onnx_backend cpu` and a separate output directory
for an FP32 reference. For pixel comparisons, use
`--output_format exr --exr_dtype float` in both runs. On an eight-column NPU,
IRON distributes each projection across 32 compute tiles. Other supported
devices use 16 tiles across four columns. End-to-end utilization also
depends on how much time each graph spends in its CPU operators.

## Stitch a review video

Render each backend on the same full clip with
`--output_format exr --exr_dtype float --outputs alpha fg`. Use
`--onnx_backend migraphx` and the DLL paths from the
[MIGraphX guide](onnx-windows.md) for the ROCm reference. Pass each backend's
output directory and the original clip to the stitching script. The script
uses OpenCV, NumPy, FFmpeg and FFprobe.

```powershell
python scripts/stitch_review.py clip.mov out-review/clip.mp4 `
  --render "IRON=out-review/iron" `
  --render "ROCm=out-review/rocm" `
  --render "FP32 CPU=out-review/cpu"
```

The MP4 shows each matte and its checkerboard composite. All render
sequences must cover the full source clip and share a resolution. The source
can have higher resolution than the renders.

## Run native-resolution ONNX comparisons

`scripts/test_onnx_video.py` detects the clip's native size and automatically
exports or reuses an ONNX bundle for the padded resolution and Hann window.
Each bundle is specialized to that shape. The default input is the supplied
4096×2160 Teats of Steel clip, which uses a 4096×2176 model input.

```powershell
uv run scripts/test_onnx_video.py --interactive
uv run scripts/test_onnx_video.py --interactive --dry-run
```

Run from the repository root in a prepared development environment. Export
and every selected backend use the Python interpreter selected by `uv`.
IRON requires the XRT setup and Python bindings in that environment.
Native ROCm requires a ROCm-enabled PyTorch build in the same environment.
The Windows setup described here uses Python 3.13 for XRT. AMD's Windows
ROCm 7.2.1 PyTorch wheels use Python 3.12, so run those two setups separately.
The runner defaults to the first eight frames and writes a review MP4, EXRs,
and per-backend logs under `out-review`.
Pass a different clip as the positional argument, `--all-frames` for a full
render, or `--bundle` to reuse an existing matching bundle. Add
`--backends cpu iron migraphx --migraphx-bin <folder> --rocm-bin <folder>`
to include the ROCm reference.

### Compare the three AMD backends with uv

The PowerShell launcher uses the same development environment as the Python
runner and supplies this checkout's default MIGraphX and ROCm DLL paths.

```powershell
.\scripts\compare_amd_backends.ps1 -DryRun
.\scripts\compare_amd_backends.ps1
.\scripts\compare_amd_backends.ps1 -Interactive
```

The launcher defaults to the first eight frames of the 4K clip. Use
`-Clip <path>` for another source, `-Frames <count>` for a different excerpt,
or `-AllFrames` for the full clip. Run `Get-Help .\scripts\compare_amd_backends.ps1`
to see the DLL path overrides.

Use `-Interactive` in PowerShell or `--interactive` in the Python runner
to select workloads by number or name. Enter accepts the displayed defaults.

The backends run sequentially with the same input and Hann settings.
The runner prints each result and its absolute log path as it finishes.
If IRON or native ROCm is unavailable, the runner records the reason and
continues with the other selected workloads. It saves the final summary in
`results.txt`. Backend wall time includes model loading,
compilation, inference, and EXR writes. ONNX export and review stitching have
separate timings. The review MP4 includes every backend that completed.

Set `$env:CORRIDORKEY_IRON_PROFILE = '1'` to log graph time, time outside
offloaded projections, packing and readback time, and XRT submission and
wait time. XRT submission and wait time includes host overhead.

Eight-column devices default to 4096 rows per dispatch. Four-column devices
default to 1024. Set `$env:CORRIDORKEY_IRON_ROW_CHUNK = '1024'` to compare
against the smaller dispatch size on an eight-column device. Larger chunks
reduce launch count and increase staging buffer allocation. Each chunk
setting compiles its own cached design.
