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

## Export for your footage and compare with PyTorch ROCm

The 256×128 example is a smoke test. Downscaling a wide shot to that size can erase small performers from the matte. Use the original plate and pass it as `--input` to derive the bundle's padded dimensions. A 1920×1080 plate exports at 1920×1152 and renders back to 1920×1080.

```powershell
$clip = 'test/Stuntwors_C_Key_footage_003.mov'
$bundle = 'weights/onnx-stuntwors-1152x1920-t2'
& $python export_onnx.py --input $clip --frames 2 --output $bundle --verify
& $python infer.py --input $clip --output_dir out-onnx-cpu --onnx_bundle $bundle `
  --onnx_backend cpu --hann_stride 1 --outputs alpha checker
```

For an independent reference, install [AMD's ROCm build of PyTorch](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/windows/install-pytorch.html) and the repository requirements in a separate environment. Set `$rocmPython` to that environment's Python. Use the same clip, Hann window and stride, and any hint flags on both runs.

```powershell
$env:MIOPEN_DEBUG_GCN_ASM_KERNELS = '0'
$env:MIOPEN_FIND_MODE = 'FAST'
& $rocmPython infer.py --device rocm --input $clip --output_dir out-pytorch-rocm `
  --hann_chunk 2 --hann_stride 1 --low_vram --low_vram_foundation_chunk 1 `
  --outputs alpha checker
```

`--device rocm` checks for a HIP build of PyTorch and defaults to FP32 for comparison with the exported graphs. The run loads the checkpoint directly.

The exported frame count is the exact stage 1 Hann window length and becomes the default `--hann_chunk`. When the source clip is shorter than `--frames`, `--input` caps the export to the clip length. If inference selects a shorter excerpt with `--num_frames`, export a window no longer than that excerpt. Stage 2 processes one frame per call.
