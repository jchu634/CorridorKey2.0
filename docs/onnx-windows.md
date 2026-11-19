# CorridorKey ONNX on Windows

CorridorKey exports five ONNX graphs using the released weights. C-RADIO and MoGe extract features per frame. RVM passes its recurrent state between frames. Stage 1 produces a baton and auxiliary alpha for each temporal window. Stage 2 refines the blended baton into the final alpha and foreground. The existing Python pipeline handles video I/O, hints, window blending, and output rendering.

## Set up TheRock and MIGraphX

Follow the [native Windows MIGraphX build guide](build-migraphx-windows.md) to install TheRock and build the DLLs. Keep the Developer PowerShell session open so $migraphxBin and $rocmBin are available for inference. Install FFmpeg and put it on PATH before running CorridorKey.

## Export and run

Run the commands from the `CorridorKey2.0` repository root. Its C-RADIO submodule lives at `third_party/C-RADIOv4-SO400M` and pins NVIDIA's upstream revision `c0457f5`. Install Git LFS, then initialize the submodule with its large files deferred to the weight download step.

```powershell
git lfs install --local
$previousLfsSkipSmudge = $env:GIT_LFS_SKIP_SMUDGE
$env:GIT_LFS_SKIP_SMUDGE = '1'
try {
  git submodule update --init -- third_party/C-RADIOv4-SO400M
} finally {
  $env:GIT_LFS_SKIP_SMUDGE = $previousLfsSkipSmudge
}
```

The weight downloader fetches `model.safetensors` for the initialized submodule. With smudging deferred, the alternate upstream `.pth.tar` checkpoint stays an LFS pointer. Existing checkouts and source archives can still use the snapshot under `vfms/cradio/C-RADIOv4-SO400M` when the submodule is absent. CorridorKey imports NVIDIA's encoder and exports the normalized C-RADIO graph through the root `export_onnx.py`, so the submodule uses the upstream source as shipped. An exported ONNX bundle includes `cradio.onnx` and can run independently of the submodule.

Use a separate Python environment for CorridorKey. CPU PyTorch is sufficient for exporting the models and for the video processing around GPU inference. `onnxruntime` is used by the optional FP32 CPU comparison.

```powershell
uv venv venv --python 3.12
$python = (Resolve-Path venv/Scripts/python.exe).Path
uv pip install --python $python --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install --python $python -r requirements.txt onnx onnxruntime
& $python scripts/download_weights.py
& $python export_onnx.py --height 128 --width 256 --frames 2 `
  --output weights/onnx-128x256-t2 --verify
```

Set `$migraphxBin` to the MIGraphX build's `bin` directory and pass in a 256×128 test clip with at least two frames.

```powershell
$env:Path = "$migraphxBin;$rocmBin;$env:Path"
$env:MIOPEN_DEBUG_GCN_ASM_KERNELS = '0'
$env:MIGRAPHX_DISABLE_PASSES = 'eliminate_contiguous'
& $python infer.py --input clip.mp4 --output_dir out-onnx `
  --onnx_bundle weights/onnx-128x256-t2 `
  --migraphx_bin $migraphxBin --rocm_bin $rocmBin `
  --outputs alpha fg checker cutout
```

On the tested Windows stack, the MIOpen setting avoids an assembly linker failure in MoGe. The MIGraphX setting keeps contiguous copies required by the batched matrix multiplies in both matting stages. [MIOpen environment variables](https://rocmdocs.amd.com/projects/MIOpen/en/develop/reference/env_variables.html)

MIGraphX compiles each graph for the GPU when that graph is first used in a process. Allow several minutes for compilation. `--onnx_backend cpu` runs the same bundle with CPU ONNX Runtime and needs neither DLL path.

Export the bundle for the clip's **padded model height and width**. Apply `--model_scale` first if using it, then round each model dimension up to the next multiple of 128. For example, a native 1920×1080 clip uses `--height 1152 --width 1920`. The exported frame count is the exact stage 1 Hann window length and becomes the default `--hann_chunk`. A clip shorter than the exported window needs a bundle with its actual frame count. Different window lengths can change matte predictions. Stage 2 processes one frame per call.
