"""Adapt the exported graphs to the existing video inference pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .migraphx import Migraphx, MigraphxSession


class Graph:
    def __init__(self, path, migraphx, iron=None):
        if not path.is_file():
            raise FileNotFoundError(path)
        self.path = path
        self.migraphx = migraphx
        self.iron = iron
        self.session = None

    def __call__(self, **inputs):
        if self.session is None:
            print(f"  Loading {self.path.name}", flush=True)
            if self.migraphx is not None:
                self.session = MigraphxSession(self.migraphx, self.path)
            else:
                import onnxruntime as ort

                options = ort.SessionOptions()
                options.intra_op_num_threads = torch.get_num_threads()
                def open_cpu(path, options):
                    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])

                self.session = (self.iron.open_session(self.path, options, open_cpu)
                                if self.iron is not None else open_cpu(str(self.path), options))
        arrays = {name: tensor.detach().float().contiguous().numpy()
                  for name, tensor in inputs.items()}
        if self.migraphx is not None:
            values = self.session.run(arrays)
        elif self.iron is not None:
            values = self.iron.run(self.path.name, self.session, arrays)
        else:
            values = self.session.run(None, arrays)
        return tuple(torch.from_numpy(value) for value in values)

    def close(self):
        if self.session is not None and self.migraphx is not None:
            self.session.close()
        self.session = None


class OnnxFoundations:
    def __init__(self, cradio, moge, rvm, rvm_dim):
        self.cradio, self.moge, self.rvm_graph = cradio, moge, rvm
        self.rvm_dim = rvm_dim
        # RVM's released feature normalization is already part of its graph.
        self.rvm_mean, self.rvm_std = torch.zeros(rvm_dim), torch.ones(rvm_dim)

    def __call__(self, *, rgb_cradio, rgb_moge):
        return {
            "cradio": torch.cat([self.cradio(rgb=frame)[0] for frame in rgb_cradio.split(1)]),
            "moge": torch.cat([self.moge(rgb=frame)[0] for frame in rgb_moge.split(1)]),
        }

    def rvm(self, rgb, *, state):
        if state is None:
            height, width = rgb.shape[-2:]
            state = rgb.new_zeros(1, 1 + (height // 16) * (width // 16), self.rvm_dim)
        sequence = []
        for frame in rgb.split(1, dim=1):
            features, state = self.rvm_graph(rgb=frame, state=state)
            sequence.append(features)
        return torch.cat(sequence, dim=1), state


class OnnxStage1:
    def __init__(self, graph, manifest):
        self.graph = graph
        self.d_16 = manifest["d_16"]
        self.moge_dim = manifest["moge_dim"]
        self.cradio_dim = manifest["cradio_dim"]

    def __call__(self, rgb, hint, moge, *, cradio_feat, rvm_feat, t_stride, hint_quality):
        if t_stride != 1.0:
            raise ValueError("ONNX stage 1 expects a temporal stride of 1 within windows.")
        baton, alpha = self.graph(rgb=rgb, hint=hint, quality=hint_quality, moge=moge,
                                  cradio=cradio_feat, rvm=rvm_feat)
        return {"baton": baton, "aux": alpha}

    def close(self):
        self.graph.close()


class OnnxModel:
    def __init__(self, root: Path, backend: str, migraphx_bin: Path | None, rocm_bin: Path | None):
        manifest = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
        if manifest.get("version") != 1:
            raise ValueError("Unsupported CorridorKey ONNX bundle format.")
        self.shape = (manifest["height"], manifest["width"])
        self.frames = manifest["frames"]
        self.backend = backend
        iron = None
        if backend == "iron":
            from .iron_backend import IronBackend

            iron = IronBackend()
        self.migraphx = Migraphx(migraphx_bin, rocm_bin) if backend == "migraphx" else None
        try:
            self.graphs = {name: Graph(root / f"{name}.onnx", self.migraphx, iron)
                           for name in ("cradio", "moge", "rvm", "stage1", "stage2")}
            self.foundations = OnnxFoundations(self.graphs["cradio"], self.graphs["moge"],
                                               self.graphs["rvm"], manifest["rvm_dim"])
            self.stage1 = OnnxStage1(self.graphs["stage1"], manifest)
        except BaseException:
            if self.migraphx is not None:
                self.migraphx.close()
            raise

    def validate_clip(self, shape, frames, chunk, stride):
        if shape != self.shape:
            raise ValueError(f"Clip pads to {shape}, but this bundle expects {self.shape} (height, width).")
        if min(chunk, frames) != self.frames:
            raise ValueError(f"The clip produces a {min(chunk, frames)}-frame Hann window, "
                             f"but this bundle expects {self.frames} frames.")
        if not 1 <= stride <= chunk:
            raise ValueError("The Hann stride must be between one and the window length.")

    def stage2(self, rgb, baton):
        return self.graphs["stage2"](rgb=rgb, baton=baton)[0]

    def release_foundations(self):
        for name in ("cradio", "moge", "rvm"):
            self.graphs[name].close()

    def close(self):
        for graph in self.graphs.values():
            graph.close()
        if self.migraphx is not None:
            self.migraphx.close()
