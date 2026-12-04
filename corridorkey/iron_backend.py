"""Run dense ONNX projections through IRON/MLIR-AIE."""

import sys
from math import prod
from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from uuid import uuid4
from weakref import WeakValueDictionary

import numpy as np

MAX_FEATURES = 8192
ROW_CHUNK = 1024
MAX_ROW_CHUNK = 4096
_engines = WeakValueDictionary()
# IRON can reuse a compiled kernel's XRT run slot across model instances.
_dispatch_lock = Lock()


def require_iron_device():
    try:
        import aie.iron as iron
        from aie.utils.probe import check_bindings

        from .iron_gemm import AIE_ROWS
    except (ImportError, OSError) as error:
        raise RuntimeError(
            f"MLIR-AIE v1.4.5 could not load with {sys.executable}: {error}"
        ) from error

    device = iron.get_current_device()
    if device is None:
        bindings = check_bindings()
        raise RuntimeError(
            f"IRON could not detect an NPU with {sys.executable}. {bindings.detail}. "
            "Load the XRT setup for this Python environment and check the device with xrt-smi examine."
        )
    if device.cols < AIE_ROWS:
        raise RuntimeError(
            f"IRON needs at least {AIE_ROWS} NPU columns, but detected {device.cols}."
        )
    return device


class IronMatMul:
    def __init__(self):
        device = require_iron_device()
        import aie.iron as iron
        from ml_dtypes import bfloat16

        from .iron_gemm import ROW_BLOCK, TILE_K, TILE_N, dense_gemm

        self.cols = 8 if device.cols >= 8 else 4
        self.design = dense_gemm
        self.alignment = (ROW_BLOCK, TILE_K, TILE_N * self.cols)
        default_chunk = MAX_ROW_CHUNK if self.cols == 8 else ROW_CHUNK
        try:
            self.row_chunk = int(
                environ.get("CORRIDORKEY_IRON_ROW_CHUNK", default_chunk)
            )
        except ValueError as error:
            raise ValueError(
                "CORRIDORKEY_IRON_ROW_CHUNK must be an integer."
            ) from error
        if (
            not ROW_BLOCK <= self.row_chunk <= MAX_ROW_CHUNK
            or self.row_chunk % ROW_BLOCK
        ):
            raise ValueError(
                f"CORRIDORKEY_IRON_ROW_CHUNK must be a multiple of {ROW_BLOCK} "
                f"between {ROW_BLOCK} and {MAX_ROW_CHUNK}."
            )
        self.buffers = (
            iron.zeros((self.row_chunk * MAX_FEATURES,), dtype=bfloat16, device="npu"),
            iron.zeros((MAX_FEATURES**2,), dtype=bfloat16, device="npu"),
            iron.zeros(
                (self.row_chunk * MAX_FEATURES,), dtype=np.float32, device="npu"
            ),
        )
        self.calls = 0
        self.profile = environ.get("CORRIDORKEY_IRON_PROFILE") == "1"
        self.dispatch_seconds = 0.0
        self.projection_seconds = 0.0

    def __call__(self, lhs, rhs, result=None):
        rows = prod(lhs.shape[:-1])
        k, n = rhs.shape
        if result is None:
            result = np.empty((*lhs.shape[:-1], n), dtype=np.float32)
        if rows == 0:
            return result
        started = perf_counter() if self.profile else 0.0

        a, b, c = self.buffers
        row_block, tile_k, col_block = self.alignment
        k_pad = ((k + tile_k - 1) // tile_k) * tile_k
        n_pad = ((n + col_block - 1) // col_block) * col_block
        left = lhs.reshape(rows, k)
        out = result.reshape(rows, n)
        with _dispatch_lock:
            # Keep the compiled buffer sizes fixed and synchronize only the used ranges.
            packed_b = b.subview(0, (k_pad, n_pad)).numpy_view()
            packed_b[:k, :n] = rhs
            packed_b[k:, :] = 0
            packed_b[:k, n:] = 0
            for start in range(0, rows, self.row_chunk):
                stop = min(start + self.row_chunk, rows)
                m = stop - start
                m_pad = ((m + row_block - 1) // row_block) * row_block
                packed_a = a.subview(0, (m_pad, k_pad)).numpy_view()
                packed_a[:m, :k] = left[start:stop]
                packed_a[m:, :] = 0
                packed_a[:m, k:] = 0
                if self.profile:
                    dispatch_started = perf_counter()
                self.design(a, b, c, M=m_pad, K=k_pad, N=n_pad, cols=self.cols)
                if self.profile:
                    self.dispatch_seconds += perf_counter() - dispatch_started
                out[start:stop] = c.subview(0, (m_pad, n_pad)).numpy()[:m, :n]
                self.calls += 1
            if self.profile:
                self.projection_seconds += perf_counter() - started

        return result

    def attention(self, q, kt, v, result):
        from .iron_attention import attention

        started = perf_counter() if self.profile else 0.0
        with _dispatch_lock:
            calls, dispatch = attention(q, kt, v, result, profile=self.profile)
            self.calls += calls
            if self.profile:
                self.dispatch_seconds += dispatch
                self.projection_seconds += perf_counter() - started


def partition(model, domain, engine_id):
    """Replace FP32 MatMul nodes whose right operand is a dense weight matrix."""
    from onnx import TensorProto, helper

    graph = model.graph
    overridable = {value.name for value in graph.input}
    weights = {
        value.name
        for value in graph.initializer
        if value.name not in overridable
        and value.data_type == TensorProto.FLOAT
        and len(value.dims) == 2
        and all(128 <= dim <= MAX_FEATURES for dim in value.dims)
    }
    count = 0
    for node in graph.node:
        if node.domain not in ("", "ai.onnx") or node.op_type != "MatMul":
            continue
        if node.input[1] in weights:
            node.domain = domain
            node.op_type = "CorridorKeyIronMatMul"
            node.attribute.append(helper.make_attribute("engine", engine_id))
            count += 1
    if count and not any(item.domain == domain for item in model.opset_import):
        model.opset_import.append(helper.make_opsetid(domain, 1))
    return count


class IronBackend:
    def __init__(self):
        try:
            import onnx
        except ImportError as error:
            raise RuntimeError("The IRON backend requires onnx.") from error
        self.onnx = onnx
        native_library = Path(__file__).resolve().parents[1] / "tmp" / "iron_ort.dll"
        self.fused_attention = False
        if sys.platform == "win32" and native_library.is_file():
            self.fused_attention = (
                _register_native_operator(native_library)
                and environ.get("CORRIDORKEY_IRON_ATTENTION", "1") == "1"
            )
            self.domain = "corridorkey.iron"
            self.library = str(native_library)
            self.adapter = "native ORT"
        else:
            try:
                import onnxruntime_extensions as extensions
            except ImportError as error:
                raise RuntimeError(
                    "Build the native IRON adapter or install onnxruntime-extensions."
                ) from error
            _register_operator(extensions)
            self.domain = extensions.default_opset_domain()
            self.library = extensions.get_library_path()
            self.adapter = "ORT Extensions"
        self.engine = IronMatMul()
        self.engine_id = uuid4().hex
        _engines[self.engine_id] = self.engine

    def open_session(self, path, options, create_session):
        model = self.onnx.load(path)
        # Loading external data above makes the rewritten graph independent of the bundle.
        fused = 0
        if (
            self.fused_attention
            and self.engine.cols == 8
            and path.stem in {"stage1", "stage2"}
        ):
            from .iron_attention import partition_attention

            fused = partition_attention(
                model, self.domain, self.engine_id, stage2=path.stem == "stage2"
            )
        dense = partition(model, self.domain, self.engine_id)
        if not (dense or fused):
            return create_session(str(path), options)
        # Large host-side activations between IRON projections can exhaust
        # system commit when ORT retains the arena and its planned allocations.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.register_custom_ops_library(self.library)
        with TemporaryDirectory(prefix="corridorkey-iron-") as directory:
            rewritten = Path(directory) / path.name
            self.onnx.save_model(
                model, rewritten, save_as_external_data=True, location="parameters.bin"
            )
            del model
            session = create_session(str(rewritten), options)
        print(
            f"    IRON: {dense} dense projections, {fused} fused attention blocks in {path.name} "
            f"({self.engine.cols} columns, {self.engine.row_chunk} rows/dispatch, {self.adapter})",
            flush=True,
        )
        return session

    def run(self, name, session, inputs):
        engine = self.engine
        if not engine.profile:
            return session.run(None, inputs)
        calls, dispatch, projections = (
            engine.calls,
            engine.dispatch_seconds,
            engine.projection_seconds,
        )
        started = perf_counter()
        result = session.run(None, inputs)
        elapsed = perf_counter() - started
        projected = engine.projection_seconds - projections
        dispatched = engine.dispatch_seconds - dispatch
        print(
            f"    IRON profile {name}: {elapsed:.3f}s graph, "
            f"{elapsed - projected:.3f}s outside projections, "
            f"{projected - dispatched:.3f}s packing/readback, "
            f"{dispatched:.3f}s dispatch/wait, {engine.calls - calls} launches",
            flush=True,
        )
        return result


_registration_lock = Lock()
_registered = False
_native_registration = None


def _register_native_operator(path):
    import ctypes as ct

    global _native_registration
    with _registration_lock:
        if _native_registration is not None:
            return _native_registration[2] is not None
        float_ptr = ct.POINTER(ct.c_float)
        callback_type = ct.CFUNCTYPE(
            ct.c_int,
            ct.c_char_p,
            float_ptr,
            float_ptr,
            float_ptr,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_void_p,
            ct.c_size_t,
        )

        @callback_type
        def matmul(engine, a, b, out, rows, k, n, error, error_size):
            try:
                lhs = np.ctypeslib.as_array(a, shape=(rows * k,)).reshape(rows, k)
                rhs = np.ctypeslib.as_array(b, shape=(k * n,)).reshape(k, n)
                result = np.ctypeslib.as_array(out, shape=(rows * n,)).reshape(rows, n)
                _engines[engine.decode("ascii")](lhs, rhs, result)
                return 0
            except BaseException as exc:
                message = f"IRON MatMul failed: {exc!r}".encode(
                    "utf-8", errors="replace"
                )
                message = message[: error_size - 1]
                ct.memmove(error, message, len(message))
                return 1

        library = ct.CDLL(str(path))
        library.SetIronDispatch.argtypes = [callback_type]
        library.SetIronDispatch.restype = None
        library.SetIronDispatch(matmul)
        attention = None
        if hasattr(library, "SetIronAttentionDispatch"):
            sizes = ct.POINTER(ct.c_int64)
            attention_type = ct.CFUNCTYPE(
                ct.c_int,
                ct.c_char_p,
                float_ptr,
                float_ptr,
                float_ptr,
                float_ptr,
                sizes,
                sizes,
                ct.c_void_p,
                ct.c_size_t,
            )

            @attention_type
            def attention(engine, q, kt, v, out, q_shape, v_shape, error, error_size):
                try:
                    q_dims, v_dims = tuple(q_shape[:4]), tuple(v_shape[:4])
                    k_dims = (*v_dims[:2], v_dims[3], v_dims[2])
                    arrays = [
                        np.ctypeslib.as_array(data, shape=(prod(dims),)).reshape(dims)
                        for data, dims in zip(
                            (q, kt, v, out), (q_dims, k_dims, v_dims, q_dims)
                        )
                    ]
                    _engines[engine.decode("ascii")].attention(*arrays)
                    return 0
                except BaseException as exc:
                    message = f"IRON attention failed: {exc!r}".encode(
                        "utf-8", errors="replace"
                    )
                    message = message[: error_size - 1]
                    ct.memmove(error, message, len(message))
                    return 1

            library.SetIronAttentionDispatch.argtypes = [attention_type]
            library.SetIronAttentionDispatch.restype = None
            library.SetIronAttentionDispatch(attention)
        # ORT may call the function pointer until the last session is destroyed.
        _native_registration = library, matmul, attention
        return attention is not None


def _register_operator(extensions):
    global _registered
    with _registration_lock:
        if _registered:
            return

        @extensions.onnx_op(
            op_type="CorridorKeyIronMatMul",
            inputs=[extensions.PyOp.dt_float, extensions.PyOp.dt_float],
            outputs=[extensions.PyOp.dt_float],
            attrs={"engine": extensions.PyOp.dt_string},
        )
        def matmul(lhs, rhs, engine):
            return _engines[engine](lhs, rhs)

        extensions.enable_py_op(True)
        _registered = True
