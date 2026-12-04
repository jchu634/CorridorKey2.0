#!/usr/bin/env python3
"""Check the ONNX-to-NPU path on an XRT-accessible Ryzen AI machine."""
from math import prod
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from ml_dtypes import bfloat16
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from corridorkey.iron_backend import IronBackend
    from corridorkey.onnx_model import Graph

    rng = np.random.default_rng(712)
    backend = IronBackend()
    for shape, n in (((2, 9, 384), 768), ((257, 513), 129),
                     ((128, 1280), 3200), ((9, 1152), 4304),
                     ((2177, 384), 384), ((2049, 512), 1280),
                     ((4352, 2816), 6080)):
        chunk = backend.engine.row_chunk
        launches = (prod(shape[:-1]) + chunk - 1) // chunk
        lhs = rng.normal(0, 0.1, shape).astype(np.float32)
        rhs = rng.normal(0, 0.1, (shape[-1], n)).astype(np.float32)
        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("MatMul", ["lhs", "rhs"], ["out"])], "dense",
                [helper.make_tensor_value_info("lhs", TensorProto.FLOAT, shape)],
                [helper.make_tensor_value_info("out", TensorProto.FLOAT, (*shape[:-1], n))],
                [numpy_helper.from_array(rhs, "rhs")],
            ),
            ir_version=10, opset_imports=[helper.make_opsetid("", 17)],
        )

        with TemporaryDirectory() as folder:
            path = Path(folder) / "dense.onnx"
            onnx.save(model, path)
            graph = Graph(path, None, backend)
            inputs = {"lhs": torch.from_numpy(lhs)}
            try:
                graph(**inputs)
                before = backend.engine.calls
                started = perf_counter()
                actual, = graph(**inputs)
                elapsed = perf_counter() - started
            finally:
                graph.close()

        assert backend.engine.calls - before == launches
        expected = lhs.astype(bfloat16).astype(np.float32) @ rhs.astype(bfloat16).astype(np.float32)
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-4, atol=2e-5)
        print(f"{shape} @ {rhs.shape}: {launches} NPU launch(es), {elapsed:.3f}s warm, "
              f"max abs error {np.max(np.abs(actual.numpy() - expected)):.3g}")

    if backend.fused_attention and backend.engine.cols == 8:
        check_attention(backend, Graph, rng)


def check_attention(backend, graph_type, rng):
    shape = (1, 2, 8193, 64)
    kt_shape = (*shape[:2], shape[-1], shape[-2])
    q = rng.standard_normal(shape, dtype=np.float32) * 0.18
    kt = rng.standard_normal(kt_shape, dtype=np.float32) * 0.18
    v = rng.standard_normal(shape, dtype=np.float32)
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["q", "kt"], ["score"]),
             helper.make_node("Softmax", ["score"], ["p"], axis=-1),
             helper.make_node("MatMul", ["p", "v"], ["out"])],
            "attention",
            [helper.make_tensor_value_info(name, TensorProto.FLOAT, array.shape)
             for name, array in (("q", q), ("kt", kt), ("v", v))],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT, shape)],
        ),
        ir_version=10, opset_imports=[helper.make_opsetid("", 17)],
    )
    with TemporaryDirectory() as folder:
        path = Path(folder) / "stage1.onnx"
        onnx.save(model, path)
        graph = graph_type(path, None, backend)
        before = backend.engine.calls
        try:
            actual, = graph(q=torch.from_numpy(q), kt=torch.from_numpy(kt), v=torch.from_numpy(v))
        finally:
            graph.close()

    assert backend.engine.calls - before == 2
    rows = [0, 15, 16, 8191, 8192]
    scores = q[:, :, rows, :] @ kt
    probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
    expected = (probabilities / probabilities.sum(axis=-1, keepdims=True)) @ v
    selected = actual.numpy()[:, :, rows, :]
    np.testing.assert_allclose(selected, expected, rtol=0.02, atol=0.003)
    print(f"Fused attention across two query dispatches, "
          f"max abs error {np.max(np.abs(selected - expected)):.3g}")


if __name__ == "__main__":
    main()
