# Third-Party Notices

CorridorKey v2 is licensed under the Corridor Key Licence (see `LICENSE`).
It depends on the third-party components below, which are not owned by
Corridor Digital LLC and remain under their own licenses.

The three foundation models are not redistributed in this repository or in the
CorridorKey Hugging Face repository. `scripts/download_weights.py` fetches them
from their original publishers.

## C-RADIOv4-SO400M

- Publisher: NVIDIA Corporation
- Source: https://huggingface.co/nvidia/C-RADIOv4-SO400M
- License: [NVIDIA Open Model License](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf)
- Use: frozen visual feature extractor. The upstream submodule is at
  `third_party/C-RADIOv4-SO400M`. The snapshot fallback is under `vfms/cradio/`.

Licensed by NVIDIA Corporation under the NVIDIA Open Model License.

## MoGe-2 ViT-B

- Publisher: Microsoft Corporation
- Source: https://github.com/microsoft/MoGe, weights at https://huggingface.co/Ruicheng/moge-2-vitb-normal
- License: MIT (code and weights)
- Use: frozen geometry feature extractor. The model code is vendored in
  `third_party/MoGe/` with its license at `third_party/MoGe/LICENSE`; weights
  are downloaded to `vfms/moge/`.

The vendored MoGe code includes DINOv2 (Meta Platforms, Inc.), licensed under
the Apache License 2.0, also reproduced in `third_party/MoGe/LICENSE`.

## MLIR-AIE

`corridorkey/iron_gemm.py` adapts the [MLIR-AIE v1.4.5 whole-array matrix
multiply example](https://github.com/Xilinx/mlir-aie/blob/v1.4.5/programming_examples/basic/matrix_multiplication/whole_array/whole_array.py)
by Advanced Micro Devices, Inc. It uses a fixed four-column grid and waits
for every DMA transfer. The code is under Apache 2.0 with LLVM exception.
See [the license text](third_party/LICENSE.mlir-aie.txt).

## RVM (Recurrent Video MAE), small

- Publisher: Google DeepMind
- Source: https://github.com/google-deepmind/representations4d
- License: Apache License 2.0 (code), Creative Commons Attribution 4.0 (weights)
- Use: frozen recurrent video feature extractor. `corridorkey/rvm.py` is a
  PyTorch port of the reference architecture; weights are downloaded to
  `vfms/rvm/`.
