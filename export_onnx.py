#!/usr/bin/env python3
"""Export a fixed padded-resolution CorridorKey v2 ONNX bundle."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from corridorkey.runtime import InferenceConfig, RuntimePaths, load_model
from corridorkey.video_io import probe_frame_dir_meta, probe_video_meta


def rms_norm_symbolic(graph, inputs, normalized_shape, weight, eps):
    from torch.onnx import symbolic_helper

    dims = symbolic_helper._parse_arg(normalized_shape, "is")
    axes = graph.op("Constant", value_t=torch.arange(-len(dims), 0, dtype=torch.int64))
    epsilon = (torch.finfo(torch.float32).eps if symbolic_helper._is_none(eps)
               else symbolic_helper._parse_arg(eps, "f"))
    eps_value = graph.op("Constant", value_t=torch.tensor(epsilon, dtype=torch.float32))
    power = graph.op("Mul", inputs, inputs)
    mean = graph.op("ReduceMean", power, axes, keepdims_i=1)
    rms = graph.op("Sqrt", graph.op("Add", mean, eps_value))
    normalized = graph.op("Div", inputs, rms)
    return normalized if symbolic_helper._is_none(weight) else graph.op("Mul", normalized, weight)


def permute_symbolic(graph, inputs, axes):
    from torch.onnx import symbolic_helper

    perm = symbolic_helper._parse_arg(axes, "is")
    return graph.op("Transpose", inputs, perm_i=[axis % len(perm) for axis in perm])


class FoundationGraph(nn.Module):
    def __init__(self, foundations, name):
        super().__init__()
        self.foundations = foundations
        self.name = name

    def forward(self, rgb):
        # Each graph keeps just the selected foundation and its normalization.
        return self.foundations(**{f"rgb_{self.name}": rgb})[self.name]


class RvmGraph(nn.Module):
    def __init__(self, foundations):
        super().__init__()
        self.rvm = foundations.rvm
        self.register_buffer("mean", foundations.rvm_mean.view(1, 1, -1, 1, 1))
        self.register_buffer("std", foundations.rvm_std.view(1, 1, -1, 1, 1).clamp(min=1e-6))

    def forward(self, rgb, state):
        features, state = self.rvm(rgb, state=state)
        return (features - self.mean) / self.std, state


class Stage1Graph(nn.Module):
    def __init__(self, stage):
        super().__init__()
        self.stage = stage

    def forward(self, rgb, hint, quality, moge, cradio, rvm):
        outputs = self.stage(rgb, hint, moge, cradio_feat=cradio, rvm_feat=rvm,
                             hint_quality=quality)
        return outputs["baton"], outputs["aux"][:, :, :1]


class Stage2Graph(nn.Module):
    def __init__(self, stage):
        super().__init__()
        self.stage = stage

    def forward(self, rgb, baton):
        result = self.stage(rgb, baton)
        return result[0] if isinstance(result, tuple) else result


def export_graph(root, name, module, inputs, outputs, verify, *, alternate_inputs=None):
    from onnx import checker

    print(f"Exporting {name}", flush=True)
    module.eval()
    path = root / f"{name}.onnx"
    args = tuple(inputs.values())
    with torch.no_grad():
        torch.onnx.export(module, args, str(path), input_names=list(inputs),
                          output_names=list(outputs), opset_version=18, dynamo=False)
    checker.check_model(str(path))
    if verify:
        import numpy as np
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = torch.get_num_threads()
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        cases = {"trace inputs": inputs}
        if alternate_inputs is not None:
            label, replacements = alternate_inputs
            cases[label] = inputs | replacements
        for case, feed in cases.items():
            actual = session.run(None, {k: v.numpy() for k, v in feed.items()})
            with torch.no_grad():
                expected = module(*feed.values())
            if isinstance(expected, torch.Tensor):
                expected = (expected,)
            for label, ref, value in zip(outputs, expected, actual, strict=True):
                if not np.isfinite(value).all():
                    raise ValueError(f"Non-finite ONNX output in {name}.{label} ({case})")
                np.testing.assert_allclose(value, ref.numpy(), rtol=0.003, atol=0.0005,
                                           err_msg=f"{name}.{label} ({case})")
        print(f"  {name} matches FP32 PyTorch", flush=True)


def export_bundle(model, root, height, width, frames, verify):
    h64, w64 = height // 64, width // 64
    stage = model.stage1
    if not all((stage.moge_dim, stage.cradio_dim, stage.rvm_dim)):
        raise ValueError("This exporter expects the released checkpoint with all three foundations.")
    foundations = model.foundations
    cradio, moge = foundations.cradio, foundations.moge
    radio_rgb = torch.rand(1, 3, height // 4, width // 4)
    moge_rgb = torch.rand(1, 3, height * 7 // 32, width * 7 // 32)
    foundations.moge = None
    export_graph(root, "cradio", FoundationGraph(foundations, "cradio"),
                 {"rgb": radio_rgb}, ("features",), verify)
    foundations.cradio, foundations.moge = None, moge
    encoder = moge.encoder
    backbone = encoder.backbone
    # MoGe already receives the requested encoder size. Bake the original
    # antialiased position table for this resolution before tracing.
    with torch.no_grad():
        tokens = torch.empty(1, 1 + h64 * w64, encoder.dim_features)
        positions = backbone.interpolate_pos_encoding(tokens, *moge_rgb.shape[-2:])
        moge_graph = FoundationGraph(foundations, "moge")
        expected = moge_graph(moge_rgb) if verify else None
    with patch.object(backbone, "interpolate_pos_encoding", lambda *_: positions):
        encoder.onnx_compatible_mode = True
        if verify:
            with torch.no_grad():
                torch.testing.assert_close(moge_graph(moge_rgb), expected, rtol=1e-5, atol=1e-5)
        export_graph(root, "moge", moge_graph, {"rgb": moge_rgb}, ("features",), verify)
    encoder.onnx_compatible_mode = False
    foundations.cradio = cradio
    rvm_graph = RvmGraph(foundations)
    rvm_rgb = radio_rgb.unsqueeze(0)
    rvm_state = torch.zeros(1, 1 + h64 * w64, stage.rvm_dim)
    with torch.no_grad():
        carried_state = rvm_graph(rvm_rgb, rvm_state)[1] if verify else None
    export_graph(root, "rvm", rvm_graph, {"rgb": rvm_rgb, "state": rvm_state},
                 ("features", "next_state"), verify,
                 alternate_inputs=("carried state", {"state": carried_state}))
    hint = torch.zeros(1, frames, 1, height, width)
    hint[:, :1].uniform_()
    quality = torch.zeros(1, frames)
    quality[:, 0] = 0.95
    no_hint = ("no hint", {"hint": torch.zeros_like(hint),
                           "quality": torch.full_like(quality, -1.0)}) if verify else None
    export_graph(root, "stage1", Stage1Graph(stage),
                 {"rgb": torch.rand(1, frames, 3, height, width),
                  "hint": hint,
                  "quality": quality,
                  "moge": torch.randn(1, frames, stage.moge_dim, h64, w64),
                  "cradio": torch.randn(1, frames, stage.cradio_dim, h64, w64),
                  "rvm": torch.randn(1, frames, stage.rvm_dim, h64, w64)},
                 ("baton", "aux_alpha"), verify, alternate_inputs=no_hint)
    export_graph(root, "stage2", Stage2Graph(model.stage2),
                 {"rgb": torch.rand(1, 1, 3, height, width),
                  "baton": torch.randn(1, 1, stage.d_16, height // 16, width // 16)},
                 ("logits",), verify)
    manifest = dict(version=1, height=height, width=width, frames=frames,
                    d_16=stage.d_16, cradio_dim=stage.cradio_dim,
                    moge_dim=stage.moge_dim, rvm_dim=stage.rvm_dim)
    (root / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path,
                        help="Derive the padded native dimensions from a video or frame directory.")
    parser.add_argument("--height", type=int, help="Padded model height")
    parser.add_argument("--width", type=int, help="Padded model width")
    parser.add_argument("--frames", type=int, required=True,
                        help="Stage 1 window length, capped to the clip length with --input.")
    parser.add_argument("--weights")
    parser.add_argument("--verify", action="store_true", help="Compare each graph to FP32 PyTorch")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    cfg = InferenceConfig()
    if args.input is not None:
        if args.height is not None or args.width is not None:
            parser.error("Pass --input or --height and --width.")
        if args.input.is_dir():
            meta = probe_frame_dir_meta(str(args.input), num_frames=-1,
                                        shape_quantum=cfg.shape_quantum,
                                        fps=cfg.frame_dir_fps, exr_linear=False, model_scale=1.0)
        else:
            meta = probe_video_meta(str(args.input), num_frames=-1,
                                    shape_quantum=cfg.shape_quantum, native_resolution=True,
                                    start_mode="begin", seed=0, model_scale=1.0,
                                    linear_brightness=1.0, linear_contrast=1.0,
                                    linear_contrast_pivot=cfg.linear_contrast_pivot)
        height, width = meta["shape_hw"]
        frames = min(args.frames, meta["num_frames"])
        if frames < 1:
            parser.error("--input must contain at least one frame")
    else:
        height, width, frames = args.height, args.width, args.frames
        if any(side is None or side <= 0 or side % cfg.shape_quantum for side in (height, width)):
            parser.error(f"--height and --width must be positive multiples of {cfg.shape_quantum}")
    output = args.output.resolve()
    if output.exists():
        parser.error(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    print(f"Exporting a {width}x{height} bundle with a {frames}-frame window", flush=True)
    model = load_model(RuntimePaths.from_package(Path(__file__).resolve().parent, args.weights),
                       device="cpu").float()
    torch.onnx.register_custom_op_symbolic("aten::rms_norm", rms_norm_symbolic, 18)
    # PyTorch accepts negative permutation axes. ONNX Transpose requires an
    # explicit permutation of the nonnegative axis indices.
    torch.onnx.register_custom_op_symbolic("aten::permute", permute_symbolic, 18)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        export_bundle(model, bundle, height, width, frames, args.verify)
        bundle.rename(output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
