# Bug report draft | MIOpen Winograd assembly fails during MoGe ONNX compilation on Windows

MIGraphX imports the FP32 MoGe encoder ONNX graph, then fails while compiling it for the GPU. MIOpen selects a Winograd assembly kernel and reports that `lld` rejects the assembler arguments. The compile call subsequently raises a Windows access violation. Expected behavior is successful compilation or a recoverable error if the selected kernel cannot build.

## Environment

- Windows 11 Pro x64 build 26300, AMD Radeon 8060S (`gfx1151`), driver `32.0.32015.16001`.
- TheRock ROCm 10.2.0 Windows wheels installed with `uv` using `rocm[libraries,devel,device-gfx1151]`.
- MIGraphX 2.19 at `c15cdc4356cf9ecf01c255258c8cbf8a17806e63`, built with MIOpen enabled and MLIR disabled. [Build steps](build-migraphx-windows.md)

## Reproduce

1. Export the CorridorKey ONNX bundle using `export_onnx.py --height 128 --width 256 --frames 2 --output weights/onnx-128x256-t2`. Its `moge.onnx` is an opset 18 encoder graph with FP32 input `rgb` shaped `[1, 3, 28, 56]`. [Export instructions](onnx-windows.md#export-and-run)
2. Omit the `MIOPEN_DEBUG_GCN_ASM_KERNELS` assignment from the [Windows inference command](onnx-windows.md#export-and-run) and run it in a fresh process with that variable unset. The failure occurs during `migraphx_program_compile` with target `gpu`, immediately after the `Loading moge.onnx` message.

```text
MIOpen: Error [BuildAsm] comgr status = ERROR (1)
lld: error: unknown argument '-Wa,-defsym,ROCM_METADATA_VERSION=5'
lld: error: unknown argument '-Wa,-defsym,FORCE_CACHE_BYPASS_ON_STORE=0'
lld: error: unknown emulation: wavefrontsize64
Code object build failed. Source: Conv_Winograd_v30_3_1_fp32_f3x2_stride1.s
OSError: exception: access violation reading 0xFFFFFFFFFFFFFFFF
```

## Workaround and result

Set `$env:MIOPEN_DEBUG_GCN_ASM_KERNELS = '0'` before starting a fresh process. With that setting, MoGe compiled and ran on the same GPU. The largest absolute feature difference from CPU ONNX Runtime was `3.05e-5` in the standalone comparison. [MIOpen environment variables](https://rocmdocs.amd.com/projects/MIOpen/en/develop/reference/env_variables.html)

The error points to the Windows MIOpen assembly build path through COMGR and `lld`. The exact failing convolution shape, solver ID, and minimal single-convolution reproducer are still open.
