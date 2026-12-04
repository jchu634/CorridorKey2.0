"""High-performance AMD XDNA2 (NPU2) inference runtime for CorridorKey 2.0.

Combines three pillars:
  1. Dynamic ATB 128x64x128 BF16 x BFP16ebs8 -> BF16 GEMM (20-23 TFLOPS on NPU2)
     with persistent pre-packed BFP16 weight slabs in XRT device memory.
  2. Custom 32-core BFP16ebs8 FlashAttention v4 (8.1-9.4 TFLOPS on NPU2)
     supporting head dims 64, 80, 96 (and smaller dims via zero-padding).
  3. Native AVX-512 + OpenMP host library (corridorkey/npu_ops.dll) for
     sub-millisecond BFP16 packing, fused SwiGLU, RMSNorm, NHWC 7x7 depthwise
     convs, QKV split+norm+RoPE, and Depatchify overlap-add.
"""

import ctypes
import math
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch


_REPO_ROOT = Path(__file__).resolve().parent.parent
_KERNELS_DIR = Path(__file__).resolve().parent / "npu_kernels"
_ATB_KERNEL_SRC = _KERNELS_DIR / "atb_mm_bfp_mixed.cc"
_ATTN_KERNEL_SRC = _KERNELS_DIR / "fast_flash_attn.cc"
_DLL_PATH = Path(__file__).resolve().parent / "npu_ops.dll"


def _find_aie_kernels_inc() -> Path:
    candidates = [
        _REPO_ROOT / "tmp" / "mlir-aie" / "aie_kernels",
    ]
    try:
        import aie
        pkg_root = Path(aie.__file__).resolve().parent.parent.parent
        candidates.extend([
            pkg_root / "aie_kernels",
            pkg_root / "include" / "aie_kernels",
        ])
    except Exception:
        pass
    for c in candidates:
        if (c / "aie_kernel_utils.h").is_file():
            return c.resolve()
    raise FileNotFoundError(
        f"Could not find aie_kernel_utils.h in any of: {[str(c) for c in candidates]}"
    )


def _load_ops_dll() -> ctypes.CDLL:
    if not _DLL_PATH.is_file():
        raise FileNotFoundError(
            f"Missing native AVX-512 ops library: {_DLL_PATH}. "
            f"Run .\\scripts\\build_npu_ops.ps1 to build it."
        )
    dll = ctypes.CDLL(str(_DLL_PATH))
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float

    dll.pack_b_atb_bfp16_f32.argtypes = [vp, vp, ci, ci, ci, ci]
    dll.pack_q_attn_v4_bf16.argtypes = [vp, vp, ci, ci, ci, ci, ci, cf, ci, ci]
    dll.pack_kv_attn_v4_bf16.argtypes = [vp, vp, vp, ci, ci, ci, ci]
    dll.pack_q_attn_v4_f32.argtypes = [vp, vp, ci, ci, ci, ci, ci, cf, ci, ci]
    dll.pack_kv_attn_v4_f32.argtypes = [vp, vp, vp, ci, ci, ci, ci]
    dll.copy_pad_bf16.argtypes = [vp, vp, ci, ci, ci, ci]
    dll.copy_unpad_bias_bf16.argtypes = [vp, vp, vp, ci, ci, ci]
    dll.copy_pad_f32_to_bf16.argtypes = [vp, vp, ci, ci, ci, ci]
    dll.copy_unpad_bias_bf16_to_f32.argtypes = [vp, vp, vp, ci, ci, ci]
    dll.swiglu_unpad_bf16.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, ci]
    dll.rmsnorm_bf16.argtypes = [vp, vp, vp, ci, ci, cf]
    dll.dwconv7x7_swiglu_nhwc_bf16.argtypes = [
        vp, vp, vp, vp, cf, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci,
    ]
    dll.dwconv7x7_nhwc_bf16.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci]
    dll.qkv_split_norm_rope_bf16.argtypes = [
        vp, vp, vp, vp, vp, vp, cf, vp, vp, ci, ci, ci, ci,
    ]
    dll.rope_inplace_bf16.argtypes = [vp, vp, vp, ci, ci, ci]
    dll.depatchify_overlap_add_bf16.argtypes = [
        vp, vp, vp, ci, ci, ci, ci, ci, ci,
    ]
    dll.im2col_bf16_pad.argtypes = [
        vp, vp, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
    ]
    dll.swin3d_qkv_window_norm_rope_f32.argtypes = [
        vp, vp, vp, vp, vp, vp, cf, vp, vp,
        ci, ci, ci, ci, ci, ci, ci, ci, ci,
    ]
    dll.swin3d_gate_unpartition_bf16.argtypes = [
        vp, vp, vp, ci, ci, ci, ci, ci, ci, ci, ci, ci,
    ]
    c_i64 = ctypes.c_int64
    dll.gather_rows_f32.argtypes = [vp, vp, vp, ci, c_i64]
    dll.scatter_rows_f32.argtypes = [vp, vp, vp, ci, c_i64]
    dll.gather_win_tok_f32.argtypes = [vp, vp, vp, ci, vp, ci, ci, ci, ci]
    dll.scatter_win_tok_f32.argtypes = [vp, vp, vp, ci, vp, ci, ci, ci, ci]
    dll.copy_attn_out_bf16.argtypes = [vp, vp, ci, ci, ci, ci, ci, ci, ci]
    dll.copy_attn_out_f32.argtypes = [vp, vp, ci, ci, ci, ci, ci, ci, ci]
    dll.im2col_cslice_bf16_pad.argtypes = [
        vp, vp, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
    ]
    dll.accum_unpad_bf16_to_f32.argtypes = [vp, vp, ci, ci, ci, ci]
    dll.f32_add_bias_to_bf16.argtypes = [vp, vp, vp, ci, ci]
    return dll


# ---------------------------------------------------------------------------
# IRON JIT Kernels (defined lazily on first import of aie.iron)
# ---------------------------------------------------------------------------

_KERNELS_INITIALIZED = False
_atb_dynamic_gemm = None
_fast_flash_attn = None


def _init_iron_kernels():
    global _KERNELS_INITIALIZED, _atb_dynamic_gemm, _fast_flash_attn
    if _KERNELS_INITIALIZED:
        return

    from ml_dtypes import bfloat16
    import aie.iron as iron
    import aie.iron.kernels as kernels
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import (
        Buffer, CompileTime, DispatchTime, ExternalFunction, In, ObjectFifo,
        Out, Program, Runtime, TaskGroup, Worker, WorkerRuntimeBarrier,
    )
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile

    aie_inc = _find_aie_kernels_inc()

    @iron.jit(aiecc_flags=["--dynamic-objFifos"])
    def atb_dynamic_gemm(
        A: In,
        B: In,
        C: Out,
        *,
        M: DispatchTime[np.int32],
        K: DispatchTime[np.int32],
        N: DispatchTime[np.int32],
        mtk: CompileTime[int] = 128,
    ):
        n_aie_cols = 8
        n_aie_rows = 4
        m, k, n = 128, 64, 128
        r, s, t = 8, 8, 8
        row_block = n_aie_rows * m  # 512
        b_tile_i32 = (k * n * 9) // 32  # 2304

        A_l2_ty = np.ndarray[(m, mtk), np.dtype[bfloat16]]
        B_l2_ty = np.ndarray[(b_tile_i32,), np.dtype[np.int32]]
        C_l2_ty = np.ndarray[(row_block, n), np.dtype[bfloat16]]
        A_l1_ty = np.ndarray[(m // 4, k), np.dtype[bfloat16]]
        B_l1_ty = np.ndarray[(b_tile_i32,), np.dtype[np.int32]]
        C_l1_ty = np.ndarray[(m, n), np.dtype[bfloat16]]
        params_ty = np.ndarray[(2,), np.dtype[np.int32]]

        zero_kernel = kernels.zero((m, n), bfloat16)
        matmul_kernel = ExternalFunction(
            "atb_mm_bfp_mixed",
            source_file=str(_ATB_KERNEL_SRC),
            arg_types=[A_l1_ty, B_l1_ty, C_l1_ty],
            compile_flags=[f"-I{aie_inc}"],
        )

        A_l3l2_fifos, A_l2l1_fifos = [], []
        B_l3l2_fifos, B_l2l1_fifos = [], []
        C_l1l2_fifos = [[] for _ in range(n_aie_rows)]
        C_l2l3_fifos = []

        a_l3l2_dims = TensorAccessPattern.full((mtk // k, m, k)).permute((1, 0, 2))
        a_l2l1_in_dims = TensorAccessPattern.full((mtk // k * 4, m // 4, k // s, s)).permute((0, 2, 1, 3))
        a_l2l1_out_dims = TensorAccessPattern.full((m // 4 // r, k // s, r * s)).permute((1, 0, 2))

        for row in range(n_aie_rows):
            a_l3l2 = ObjectFifo(A_l2_ty, name=f"A_L3L2_{row}", depth=2, from_stream_per_cons=a_l3l2_dims)
            A_l3l2_fifos.append(a_l3l2)
            A_l2l1_fifos.append(
                a_l3l2.cons().forward(
                    obj_type=A_l1_ty, name=f"A_L2L1_{row}", depth=2,
                    to_stream=a_l2l1_in_dims, from_stream=a_l2l1_out_dims,
                )
            )

        for col in range(n_aie_cols):
            b_l3l2 = ObjectFifo(B_l2_ty, name=f"B_L3L2_{col}", depth=2)
            B_l3l2_fifos.append(b_l3l2)
            B_l2l1_fifos.append(b_l3l2.cons().forward(obj_type=B_l1_ty, name=f"B_L2L1_{col}", depth=2))

        c_l2l3_dims = TensorAccessPattern.full((m, n)).tile((r, t)).inverse()
        for col in range(n_aie_cols):
            c_l2l3 = ObjectFifo(C_l2_ty, name=f"C_L2L3_{col}", depth=2, to_stream=c_l2l3_dims)
            C_l2l3_fifos.append(c_l2l3)
            c_tmp = c_l2l3.prod().join(
                [m * n * i for i in range(n_aie_rows)],
                obj_types=[C_l1_ty] * n_aie_rows,
                names=[f"C_L1L2_{col}_{row}" for row in range(n_aie_rows)],
                depths=[1] * n_aie_rows,
            )
            for row in range(n_aie_rows):
                C_l1l2_fifos[row].append(c_tmp[row])

        def core_fn(in_a, in_b, out_c, params, ready, zero, matmul):
            ready.wait_for_value(1)
            k_tiles, out_tiles = params[0], params[1]
            ready.release_with_value(1)
            for _ in range_(out_tiles):
                elem_out = out_c.acquire(1)
                zero(elem_out)
                for _ in range_(k_tiles):
                    elem_in_b = in_b.acquire(1)
                    for _ in range(4):
                        elem_in_a = in_a.acquire(1)
                        matmul(elem_in_a, elem_in_b, elem_out)
                        in_a.release(1)
                    in_b.release(1)
                out_c.release(1)

        workers, controls = [], []
        for row in range(n_aie_rows):
            for col in range(n_aie_cols):
                params = Buffer(params_ty, name=f"params_{row}_{col}", use_write_rtp=True)
                ready = WorkerRuntimeBarrier()
                controls.append((params, ready))
                workers.append(Worker(
                    core_fn,
                    [A_l2l1_fifos[row].cons(), B_l2l1_fifos[col].cons(),
                     C_l1l2_fifos[row][col].prod(), params, ready, zero_kernel, matmul_kernel],
                    stack_size=0xA00,
                ))

        def sequence(a, b, c, M, K, N, A_prods, B_prods, C_conses):
            col_blocks = N // (n * n_aie_cols)
            for params, ready in controls:
                params[0] = K // k
                params[1] = (M // row_block) * col_blocks
                ready.set(1)

            A_taps = (TensorAccessPattern.full((M, K)).tile((m, mtk))
                      .repeat(col_blocks).permute((1, 0, 2, 3, 4)))
            B_taps = TensorAccessPattern.full((n_aie_cols, col_blocks, (K // k) * 4, b_tile_i32 // 4))
            C_taps = TensorAccessPattern.full((M, N)).tile((row_block, n))

            for row, group in TaskGroup.pipelined(M // row_block, depth=4):
                for col in range(n_aie_cols):
                    C_conses[col].drain(c, tap=C_taps[row, col::n_aie_cols], wait=True, group=group)
                    if col < n_aie_rows:
                        A_prods[col].fill(a, tap=A_taps[row * n_aie_rows + col], wait=True, group=group)
                    B_prods[col].fill(b, tap=B_taps[col], wait=True, group=group)

        rt = Runtime(sequence, [
            A, B, C, M, K, N,
            [f.prod() for f in A_l3l2_fifos],
            [f.prod() for f in B_l3l2_fifos],
            [f.cons() for f in C_l2l3_fifos],
        ])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    @iron.jit
    def fast_flash_attn(
        Q: In, KV: In, O: Out, *,
        waves: DispatchTime[np.int32],
        key_blocks: DispatchTime[np.int32],
        last_k_valid: DispatchTime[np.int32],
        dim: CompileTime[int],
        bq: CompileTime[int] = 32,
        use_hw_exp2: CompileTime[bool] = True,
        stack_size: CompileTime[int] = 0x1400,
    ):
        ROWS = 4
        COLS = 8
        BK = 64
        q_tile_i32 = (bq * dim * 9) // 32
        kv_tile_i32 = (2 * BK * dim * 9) // 32
        o_tile_elems = bq * dim

        q_ty = np.ndarray[(q_tile_i32,), np.dtype[np.int32]]
        q_group_ty = np.ndarray[(ROWS * q_tile_i32,), np.dtype[np.int32]]
        kv_ty = np.ndarray[(kv_tile_i32,), np.dtype[np.int32]]
        o_ty = np.ndarray[(o_tile_elems,), np.dtype[bfloat16]]
        o_group_ty = np.ndarray[(ROWS * o_tile_elems,), np.dtype[bfloat16]]
        acc_ty = np.ndarray[(o_tile_elems,), np.dtype[np.float32]]
        m_ty = np.ndarray[(bq,), np.dtype[bfloat16]]
        l_ty = np.ndarray[(bq,), np.dtype[np.float32]]
        scratch_ty = np.ndarray[(800,), np.dtype[np.int32]]
        params_ty = np.ndarray[(3,), np.dtype[np.int32]]

        cflags = [f"-I{aie_inc}", f"-DHEAD_DIM={dim}", f"-DTILE_BQ={bq}"]
        if use_hw_exp2:
            cflags.append("-DUSE_HW_EXP2")
        init_fn = ExternalFunction(
            "flash_attn_init", source_file=str(_ATTN_KERNEL_SRC),
            arg_types=[acc_ty, m_ty, l_ty], compile_flags=cflags,
        )
        step_fn = init_fn.object_file.bind(
            "flash_attn_step",
            [q_ty, kv_ty, acc_ty, m_ty, l_ty, scratch_ty, np.int32],
        )
        finish_fn = init_fn.object_file.bind(
            "flash_attn_finish",
            [acc_ty, o_ty, l_ty],
        )

        def core(q_fifo, kv_fifo, o_fifo, params, ready, init_fn, step_fn, finish_fn, acc, sm, sl, scratch):
            ready.wait_for_value(1)
            n_waves = params[0]
            n_kblocks = params[1]
            last_valid = params[2]
            ready.release_with_value(1)
            full_blocks = n_kblocks - 1
            for _ in range_(n_waves):
                init_fn(acc, sm, sl)
                query = q_fifo.acquire(1)
                for _ in range_(full_blocks):
                    pair = kv_fifo.acquire(1)
                    step_fn(query, pair, acc, sm, sl, scratch, BK)
                    kv_fifo.release(1)
                pair = kv_fifo.acquire(1)
                step_fn(query, pair, acc, sm, sl, scratch, last_valid)
                kv_fifo.release(1)
                out_tile = o_fifo.acquire(1)
                finish_fn(acc, out_tile, sl)
                o_fifo.release(1)
                q_fifo.release(1)

        workers, controls, q_prods, kv_prods, o_conses = [], [], [], [], []
        q_offsets = [row * q_tile_i32 for row in range(ROWS)]
        o_offsets = [row * o_tile_elems for row in range(ROWS)]
        for col in range(COLS):
            mem = Tile(col, 1)
            shim = Tile(col, 0)
            q_shim = ObjectFifo(q_group_ty, name=f"q{col}", depth=1)
            kv_shim = ObjectFifo(kv_ty, name=f"kv{col}", depth=2)
            o_shim = ObjectFifo(o_group_ty, name=f"o{col}", depth=1)
            q_rows = q_shim.cons().split(q_offsets, tile=mem, obj_types=[q_ty] * ROWS, depths=[1] * ROWS)
            kv_rows = kv_shim.cons().forward(tile=mem, depth=2)
            o_rows = o_shim.prod().join(o_offsets, tile=mem, obj_types=[o_ty] * ROWS, depths=[1] * ROWS)
            q_prods.append(q_shim.prod(tile=shim))
            kv_prods.append(kv_shim.prod(tile=shim))
            o_conses.append(o_shim.cons(tile=shim))
            for row in range(ROWS):
                params = Buffer(params_ty, name=f"p_{row}_{col}", use_write_rtp=True)
                ready = WorkerRuntimeBarrier()
                controls.append((params, ready))
                workers.append(Worker(
                    core,
                    [q_rows[row].cons(), kv_rows.cons(), o_rows[row].prod(),
                     params, ready, init_fn, step_fn, finish_fn,
                     Buffer(acc_ty), Buffer(m_ty), Buffer(l_ty), Buffer(scratch_ty)],
                    tile=Tile(col, row + 2),
                    stack_size=stack_size,
                ))

        def sequence(q, kv, out, waves, key_blocks, last_k_valid, q_prods, kv_prods, o_conses):
            for params, ready in controls:
                params[0] = waves
                params[1] = key_blocks
                params[2] = last_k_valid
                ready.set(1)
            q_split = 2 if q_tile_i32 > 1023 else 1
            q_tap = TensorAccessPattern.full((COLS, waves, ROWS * q_split, q_tile_i32 // q_split))
            kv_tap = TensorAccessPattern.full((COLS, key_blocks * 4, kv_tile_i32 // 4))
            o_tap = TensorAccessPattern.full((COLS, waves, ROWS * bq, dim))
            group = TaskGroup()
            for col in range(COLS):
                o_conses[col].drain(out, tap=o_tap[col], wait=True, group=group)
                q_prods[col].fill(q, tap=q_tap[col], wait=True, group=group)
                kv_prods[col].fill(kv, tap=kv_tap[col].repeat(waves), wait=True, group=group)
            group.finish()

        rt = Runtime(sequence, [Q, KV, O, waves, key_blocks, last_k_valid, q_prods, kv_prods, o_conses])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    _atb_dynamic_gemm = atb_dynamic_gemm
    _fast_flash_attn = fast_flash_attn
    _KERNELS_INITIALIZED = True


# ---------------------------------------------------------------------------
# Weight Slab Allocator (256 MB XRT BO slabs, zero per-layer BO explosion)
# ---------------------------------------------------------------------------

def _npu_max_mem_gb() -> float:
    val = os.environ.get("CORRIDORKEY_NPU_MAX_MEM_GB", "").strip()
    if not val:
        return 0.0
    try:
        return max(0.0, float(val))
    except ValueError:
        return 0.0


def _alloc_npu_zeros(shape, dtype, portable: bool):
    if portable:
        from corridorkey.npu_portable import PortableXrtTensor
        return PortableXrtTensor.zeros(shape, dtype)
    import aie.iron as iron
    return iron.zeros(shape, dtype=dtype, device="npu")


class _BSlabAllocator:
    SLAB_I32 = 64 * 1024 * 1024  # 256 MB per slab
    SLAB_BYTES = SLAB_I32 * 4

    def __init__(self, max_mem_gb: float = 0.0, portable: bool = False):
        self._portable = portable
        if 0.0 < max_mem_gb <= 8.0:
            self.SLAB_I32 = 16 * 1024 * 1024  # 64 MB per slab for <=8 GB systems
            self.SLAB_BYTES = self.SLAB_I32 * 4
        self._slabs = []
        self._offset_bytes = self.SLAB_BYTES

    def alloc(self, n_i32: int):
        n_bytes = n_i32 * 4
        aligned_bytes = (n_bytes + 63) & ~63  # 64-byte alignment
        if aligned_bytes > self.SLAB_BYTES:
            slab = _alloc_npu_zeros(((aligned_bytes + 3) // 4,), np.int32, self._portable)
            self._slabs.append(slab)
            return slab.subview(0, (n_i32,))
        if self._offset_bytes + aligned_bytes > self.SLAB_BYTES:
            slab = _alloc_npu_zeros((self.SLAB_I32,), np.int32, self._portable)
            self._slabs.append(slab)
            self._offset_bytes = 0
        # XRTTensor.subview(byte_offset, shape) takes byte offset!
        view = self._slabs[-1].subview(self._offset_bytes, (n_i32,))
        self._offset_bytes += aligned_bytes
        return view

    @property
    def num_slabs(self) -> int:
        return len(self._slabs)


# ---------------------------------------------------------------------------
# Singleton NPU2 Runtime
# ---------------------------------------------------------------------------

def _align_up(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


class NpuRuntime:
    # Keep A/C scratch BOs <= 256 MB each (128M bf16 elements)
    MAX_SCRATCH_BF16 = 128 * 1024 * 1024

    def __init__(self):
        from corridorkey.npu_portable import portable_npu_available
        self._portable = portable_npu_available()
        if not self._portable:
            _init_iron_kernels()
        self.dll = _load_ops_dll()
        self._max_mem_gb = _npu_max_mem_gb()
        if 0.0 < self._max_mem_gb <= 8.0:
            # Cap A/C scratch BOs at 64 MB each (32M bf16 elements) on <=8 GB systems
            self.MAX_SCRATCH_BF16 = 32 * 1024 * 1024
        self._b_alloc = _BSlabAllocator(max_mem_gb=self._max_mem_gb, portable=self._portable)
        self._A_dev = None
        self._C_dev = None
        self._Q_dev = None
        self._KV_dev = None
        self._O_dev = None
        self._u_scratch: Optional[torch.Tensor] = None
        self._gemm_kernel = None
        self._attn_kernels: dict[int, object] = {}
        self.stats = {
            "gemm_calls": 0,
            "swiglu_calls": 0,
            "attn_calls": 0,
            "weights_packed": 0,
            "weights_bytes": 0,
        }

    def _bf16_np_dtype(self):
        if self._portable:
            return np.uint16
        from ml_dtypes import bfloat16
        return bfloat16

    def _ensure_gemm_scratch(self, need_a: int, need_c: int):
        dt = self._bf16_np_dtype()
        if self._A_dev is None or self._A_dev.numel() < need_a:
            cap = min(self.MAX_SCRATCH_BF16, max(need_a, 64 * 1024 * 1024))
            self._A_dev = _alloc_npu_zeros((cap,), dt, self._portable)
        if self._C_dev is None or self._C_dev.numel() < need_c:
            cap = min(self.MAX_SCRATCH_BF16, max(need_c, 64 * 1024 * 1024))
            self._C_dev = _alloc_npu_zeros((cap,), dt, self._portable)

    def _ensure_attn_scratch(self, need_q_i32: int, need_kv_i32: int, need_o_bf16: int):
        dt = self._bf16_np_dtype()
        if self._Q_dev is None or self._Q_dev.numel() < need_q_i32:
            cap = max(need_q_i32, 8 * 1024 * 1024)
            self._Q_dev = _alloc_npu_zeros((cap,), np.int32, self._portable)
        if self._KV_dev is None or self._KV_dev.numel() < need_kv_i32:
            cap = max(need_kv_i32, 16 * 1024 * 1024)
            self._KV_dev = _alloc_npu_zeros((cap,), np.int32, self._portable)
        if self._O_dev is None or self._O_dev.numel() < need_o_bf16:
            cap = max(need_o_bf16, 16 * 1024 * 1024)
            self._O_dev = _alloc_npu_zeros((cap,), dt, self._portable)

    def _ensure_u_scratch(self, n_elems: int) -> torch.Tensor:
        if self._u_scratch is None or self._u_scratch.numel() < n_elems:
            self._u_scratch = torch.empty(n_elems, dtype=torch.bfloat16)
        return self._u_scratch

    def _get_gemm_kernel(self):
        if self._gemm_kernel is None:
            if self._portable:
                from corridorkey.npu_portable import PortableNpuKernel
                self._gemm_kernel = PortableNpuKernel("gemm", ["M", "K", "N"])
            else:
                from ml_dtypes import bfloat16
                # Compile ONCE with max upper-bound 1D shapes so the dispatch bridge
                # accepts any (M, K, N) subview up to MAX_SCRATCH_BF16 / SLAB_I32!
                comp = _atb_dynamic_gemm.compilable.specialize(
                    A=np.ndarray[(self.MAX_SCRATCH_BF16,), np.dtype[bfloat16]],
                    B=np.ndarray[(_BSlabAllocator.SLAB_I32,), np.dtype[np.int32]],
                    C=np.ndarray[(self.MAX_SCRATCH_BF16,), np.dtype[bfloat16]],
                    mtk=128,
                )
                self._gemm_kernel = _atb_dynamic_gemm._compile_and_build_kernel(comp, None, None)
        return self._gemm_kernel

    def _get_attn_kernel(self, dim: int):
        k = self._attn_kernels.get(dim)
        if k is None:
            if self._portable:
                from corridorkey.npu_portable import PortableNpuKernel
                k = PortableNpuKernel(f"attn{dim}", ["waves", "key_blocks", "last_k_valid"])
            else:
                from ml_dtypes import bfloat16
                bq = 64 if dim == 64 else 32
                # Upper bounds covering up to 65536 queries & 65536 keys across 8 heads
                max_q_i32 = (8 * 256 * 4 * bq * dim * 9) // 32
                max_kv_i32 = (8 * 1024 * 2 * 64 * dim * 9) // 32
                max_o_bf16 = 8 * 256 * 4 * bq * dim
                comp = _fast_flash_attn.compilable.specialize(
                    Q=np.ndarray[(max_q_i32,), np.dtype[np.int32]],
                    KV=np.ndarray[(max_kv_i32,), np.dtype[np.int32]],
                    O=np.ndarray[(max_o_bf16,), np.dtype[bfloat16]],
                    dim=dim, bq=bq, use_hw_exp2=True, stack_size=0x1400,
                )
                k = _fast_flash_attn._compile_and_build_kernel(comp, None, None)
            self._attn_kernels[dim] = k
        return k

    def warmup(self, attn_dims: tuple[int, ...] = (64, 80, 96)):
        """Compile or load cached xclbins up front so inference has zero JIT stalls."""
        # Warmup ATB GEMM (512 x 128 x 1024)
        self._ensure_gemm_scratch(512 * 128, 512 * 1024)
        b_dummy = _alloc_npu_zeros(((128 * 1024 * 9) // 32,), np.int32, self._portable)
        self._get_gemm_kernel()(
            self._A_dev.subview(0, (512 * 128,)),
            b_dummy,
            self._C_dev.subview(0, (512 * 1024,)),
            M=512, K=128, N=1024,
        )

        # Warmup FlashAttention v4 for each required head_dim
        for dim in attn_dims:
            bq = 64 if dim == 64 else 32
            q_i32 = (8 * 1 * 4 * bq * dim * 9) // 32
            kv_i32 = (8 * 2 * 2 * 64 * dim * 9) // 32
            o_elems = 8 * 4 * bq * dim
            self._ensure_attn_scratch(q_i32, kv_i32, o_elems)
            self._get_attn_kernel(dim)(
                self._Q_dev.subview(0, (q_i32,)),
                self._KV_dev.subview(0, (kv_i32,)),
                self._O_dev.subview(0, (o_elems,)),
                waves=1, key_blocks=2, last_k_valid=64,
            )

    def pack_linear_weight(self, weight_nk: torch.Tensor):
        """Pack PyTorch nn.Linear weight (N, K) into persistent NPU2 BFP16 slab."""
        w_f32 = weight_nk.detach().to(device="cpu", dtype=torch.float32).contiguous()
        N, K = int(w_f32.shape[0]), int(w_f32.shape[1])
        K_pad = _align_up(K, 128)
        N_pad = _align_up(N, 1024)
        n_i32 = (K_pad * N_pad * 9) // 32
        b_view = self._b_alloc.alloc(n_i32)
        b_np = b_view.numpy_view()
        self.dll.pack_b_atb_bfp16_f32(
            w_f32.data_ptr(), b_np.ctypes.data, K, N, K_pad, N_pad,
        )
        # Push once to device so subsequent GEMM dispatches skip TO_DEVICE sync!
        b_view.to("npu")
        self.stats["weights_packed"] += 1
        self.stats["weights_bytes"] += n_i32 * 4
        return b_view, K, N, K_pad, N_pad

    def gemm(
        self,
        x: torch.Tensor,
        b_view,
        K: int,
        N: int,
        K_pad: int,
        N_pad: int,
        bias_f32: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute x @ W^T + bias on NPU2. Accepts BF16 or FP32 (..., K), returns same dtype (..., N)."""
        orig_shape = x.shape
        orig_dtype = x.dtype
        M = x.numel() // K
        x2d = x.reshape(M, K).contiguous()
        out = torch.empty((M, N), dtype=orig_dtype)
        bias_ptr = bias_f32.data_ptr() if bias_f32 is not None else 0

        max_rows_a = (self.MAX_SCRATCH_BF16 // K_pad // 512) * 512
        max_rows_c = (self.MAX_SCRATCH_BF16 // N_pad // 512) * 512
        m_chunk_limit = max(512, min(max_rows_a, max_rows_c))

        # Split evenly if chunking is required so chunks have balanced NPU efficiency
        M_pad_total = _align_up(M, 512)
        if M_pad_total <= m_chunk_limit:
            m_step = M
        else:
            n_chunks = math.ceil(M / m_chunk_limit)
            m_step = _align_up(math.ceil(M / n_chunks), 512)
            m_step = min(m_step, m_chunk_limit)

        m_step_pad = _align_up(m_step, 512)
        self._ensure_gemm_scratch(
            m_step_pad * K_pad,
            m_step_pad * N_pad,
        )

        is_f32 = (orig_dtype == torch.float32)
        elem_bytes = 4 if is_f32 else 2
        x_base_ptr = x2d.data_ptr()
        o_base_ptr = out.data_ptr()

        for m0 in range(0, M, m_step):
            mc = min(m_step, M - m0)
            mc_pad = _align_up(mc, 512)
            a_sub = self._A_dev.subview(0, (mc_pad * K_pad,))
            c_sub = self._C_dev.subview(0, (mc_pad * N_pad,))

            a_np = a_sub.numpy_view()
            src_ptr = x_base_ptr + m0 * K * elem_bytes
            if is_f32:
                self.dll.copy_pad_f32_to_bf16(src_ptr, a_np.ctypes.data, mc, K, mc_pad, K_pad)
            else:
                self.dll.copy_pad_bf16(src_ptr, a_np.ctypes.data, mc, K, mc_pad, K_pad)

            self._get_gemm_kernel()(a_sub, b_view, c_sub, M=mc_pad, K=K_pad, N=N_pad)
            self.stats["gemm_calls"] += 1

            c_np = c_sub.numpy()
            dst_ptr = o_base_ptr + m0 * N * elem_bytes
            if is_f32:
                self.dll.copy_unpad_bias_bf16_to_f32(c_np.ctypes.data, dst_ptr, bias_ptr, mc, N, N_pad)
            else:
                self.dll.copy_unpad_bias_bf16(c_np.ctypes.data, dst_ptr, bias_ptr, mc, N, N_pad)

        return out.reshape(*orig_shape[:-1], N)

    def swiglu_mlp(
        self,
        x: torch.Tensor,
        b_gu_view,
        bias_g_f32: Optional[torch.Tensor],
        bias_u_f32: Optional[torch.Tensor],
        b_down_view,
        bias_down_f32: Optional[torch.Tensor],
        K: int,
        H: int,
        N_out: int,
        K_pad: int,
        N_gu_pad: int,
        H_pad: int,
        N_down_pad: int,
    ) -> torch.Tensor:
        """Fused SwiGLU MLP on NPU2:
        x -> A_dev -> [gate|up] in C_dev -> silu(gate)*up directly into A_dev -> down in C_dev -> out.
        Zero intermediate PyTorch allocation for (M, 2H) or (M, H)!
        """
        orig_shape = x.shape
        orig_dtype = x.dtype
        M = x.numel() // K
        x2d = x.reshape(M, K).contiguous()
        out = torch.empty((M, N_out), dtype=orig_dtype)

        bg_ptr = bias_g_f32.data_ptr() if bias_g_f32 is not None else 0
        bu_ptr = bias_u_f32.data_ptr() if bias_u_f32 is not None else 0
        bd_ptr = bias_down_f32.data_ptr() if bias_down_f32 is not None else 0

        max_rows = min(
            self.MAX_SCRATCH_BF16 // max(K_pad, H_pad),
            self.MAX_SCRATCH_BF16 // max(N_gu_pad, N_down_pad),
        )
        m_chunk_limit = max(512, (max_rows // 512) * 512)
        M_pad_total = _align_up(M, 512)
        if M_pad_total <= m_chunk_limit:
            m_step = M
        else:
            n_chunks = math.ceil(M / m_chunk_limit)
            m_step = min(m_chunk_limit, _align_up(math.ceil(M / n_chunks), 512))

        m_step_pad = _align_up(m_step, 512)
        need_a = m_step_pad * max(K_pad, H_pad)
        need_c = m_step_pad * max(N_gu_pad, N_down_pad)
        self._ensure_gemm_scratch(need_a, need_c)

        is_f32 = (orig_dtype == torch.float32)
        elem_bytes = 4 if is_f32 else 2
        x_base_ptr = x2d.data_ptr()
        o_base_ptr = out.data_ptr()

        for m0 in range(0, M, m_step):
            mc = min(m_step, M - m0)
            mc_pad = _align_up(mc, 512)

            # 1. Copy/pad x into A_dev -> fused [gate | up] into C_dev
            a1_sub = self._A_dev.subview(0, (mc_pad * K_pad,))
            c1_sub = self._C_dev.subview(0, (mc_pad * N_gu_pad,))
            a1_np = a1_sub.numpy_view()
            src_ptr = x_base_ptr + m0 * K * elem_bytes
            if is_f32:
                self.dll.copy_pad_f32_to_bf16(src_ptr, a1_np.ctypes.data, mc, K, mc_pad, K_pad)
            else:
                self.dll.copy_pad_bf16(src_ptr, a1_np.ctypes.data, mc, K, mc_pad, K_pad)

            gemm_kernel = self._get_gemm_kernel()
            gemm_kernel(a1_sub, b_gu_view, c1_sub, M=mc_pad, K=K_pad, N=N_gu_pad)

            # 2. Fused silu(gate) * up from C_dev DIRECTLY into A_dev (zero PyTorch temp!)
            c1_np = c1_sub.numpy()
            a2_sub = self._A_dev.subview(0, (mc_pad * H_pad,))
            a2_np = a2_sub.numpy_view()
            self.dll.swiglu_unpad_bf16(
                c1_np.ctypes.data, a2_np.ctypes.data,
                bg_ptr, bu_ptr, mc, H, N_gu_pad, mc_pad, H_pad,
            )

            # 3. Down-projection A_dev -> C_dev -> out
            c2_sub = self._C_dev.subview(0, (mc_pad * N_down_pad,))
            gemm_kernel(a2_sub, b_down_view, c2_sub, M=mc_pad, K=H_pad, N=N_down_pad)
            self.stats["swiglu_calls"] += 1

            c2_np = c2_sub.numpy()
            dst_ptr = o_base_ptr + m0 * N_out * elem_bytes
            if is_f32:
                self.dll.copy_unpad_bias_bf16_to_f32(c2_np.ctypes.data, dst_ptr, bd_ptr, mc, N_out, N_down_pad)
            else:
                self.dll.copy_unpad_bias_bf16(c2_np.ctypes.data, dst_ptr, bd_ptr, mc, N_out, N_down_pad)

        return out.reshape(*orig_shape[:-1], N_out)

    def flash_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """FlashAttention v4 on NPU2 for q, k, v of shape (B, H, N, D) BF16 or FP32."""
        B, H, Nq, D = q.shape
        Nk = k.shape[2]
        orig_dtype = q.dtype
        is_f32 = (orig_dtype == torch.float32)

        if D <= 64:
            D_pad, bq = 64, 64
        elif D <= 80:
            D_pad, bq = 80, 32
        elif D <= 96:
            D_pad, bq = 96, 32
        else:
            raise ValueError(f"NPU FlashAttention supports D <= 96, got D={D}")

        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        out = torch.empty((B, H, Nq, D), dtype=orig_dtype)

        ROWS = 4
        COLS = 8
        BK = 64
        # DMA repeat count limit on AIE2P is <= 256 waves per dispatch
        max_q_chunk = 256 * ROWS * bq
        if Nq <= max_q_chunk:
            q_step = Nq
        else:
            n_chunks = math.ceil(Nq / max_q_chunk)
            q_step = _align_up(math.ceil(Nq / n_chunks), ROWS * bq)
            q_step = min(q_step, max_q_chunk)

        k_blocks = math.ceil(Nk / BK)
        last_k_valid = Nk - (k_blocks - 1) * BK
        scale = 1.0 / math.sqrt(float(D))

        max_waves = math.ceil(q_step / (ROWS * bq))
        need_q_i32 = (COLS * max_waves * ROWS * bq * D_pad * 9) // 32
        need_kv_i32 = (COLS * k_blocks * 2 * BK * D_pad * 9) // 32
        need_o_bf16 = COLS * max_waves * ROWS * bq * D_pad
        self._ensure_attn_scratch(need_q_i32, need_kv_i32, need_o_bf16)

        elem_bytes = 4 if is_f32 else 2
        kv_sub = self._KV_dev.subview(0, (need_kv_i32,))

        for b in range(B):
            for h0 in range(0, H, COLS):
                hc = min(COLS, H - h0)
                k_ptr = k_c.data_ptr() + ((b * H + h0) * Nk * D) * elem_bytes
                v_ptr = v_c.data_ptr() + ((b * H + h0) * Nk * D) * elem_bytes
                kv_np = kv_sub.numpy_view()
                if is_f32:
                    self.dll.pack_kv_attn_v4_f32(k_ptr, v_ptr, kv_np.ctypes.data, hc, Nk, D, D_pad)
                else:
                    self.dll.pack_kv_attn_v4_bf16(k_ptr, v_ptr, kv_np.ctypes.data, hc, Nk, D, D_pad)
                # Sync KV once per head-group across all Q chunks!
                kv_sub.to("npu")

                q_ptr = q_c.data_ptr() + ((b * H + h0) * Nq * D) * elem_bytes
                for q0 in range(0, Nq, q_step):
                    qc = min(q_step, Nq - q0)
                    waves = math.ceil(qc / (ROWS * bq))
                    q_pad = waves * ROWS * bq
                    q_i32 = (COLS * q_pad * D_pad * 9) // 32
                    o_elems = COLS * q_pad * D_pad

                    q_sub = self._Q_dev.subview(0, (q_i32,))
                    o_sub = self._O_dev.subview(0, (o_elems,))
                    q_np = q_sub.numpy_view()
                    if is_f32:
                        self.dll.pack_q_attn_v4_f32(q_ptr, q_np.ctypes.data, hc, Nq, D, D_pad, bq, scale, q0, qc)
                    else:
                        self.dll.pack_q_attn_v4_bf16(q_ptr, q_np.ctypes.data, hc, Nq, D, D_pad, bq, scale, q0, qc)

                    self._get_attn_kernel(D_pad)(
                        q_sub, kv_sub, o_sub,
                        waves=waves, key_blocks=k_blocks, last_k_valid=last_k_valid,
                    )
                    self.stats["attn_calls"] += 1

                    # Fast OpenMP readback straight from synced O_dev BO into output tensor!
                    o_np = o_sub.numpy()
                    dst_base = out.data_ptr() + ((b * H + h0) * Nq * D) * elem_bytes
                    if is_f32:
                        self.dll.copy_attn_out_f32(
                            o_np.ctypes.data, dst_base, hc, qc, Nq, q0, q_pad, D, D_pad,
                        )
                    else:
                        self.dll.copy_attn_out_bf16(
                            o_np.ctypes.data, dst_base, hc, qc, Nq, q0, q_pad, D, D_pad,
                        )

        return out

    def rmsnorm(self, x: torch.Tensor, weight_f32: Optional[torch.Tensor], eps: float) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            w = weight_f32.to(x.dtype) if weight_f32 is not None else None
            return torch.nn.functional.rms_norm(x, (x.shape[-1],), w, eps)
        x_c = x.contiguous()
        C = x_c.shape[-1]
        N = x_c.numel() // C
        out = torch.empty_like(x_c)
        w_ptr = weight_f32.data_ptr() if weight_f32 is not None else 0
        self.dll.rmsnorm_bf16(x_c.data_ptr(), out.data_ptr(), w_ptr, N, C, float(eps))
        return out

    def dwconv7x7_swiglu(
        self,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        norm_eps: float,
        w_val_kc: torch.Tensor,
        b_val: torch.Tensor,
        w_gate_kc: torch.Tensor,
        b_gate: torch.Tensor,
        gamma: torch.Tensor,
        add_residual: bool = False,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        B, H, W, C = x_c.shape
        out = torch.empty_like(x_c)
        u_scr = self._ensure_u_scratch(H * W * C)
        self.dll.dwconv7x7_swiglu_nhwc_bf16(
            x_c.data_ptr(), out.data_ptr(), u_scr.data_ptr(),
            norm_w.data_ptr(), float(norm_eps),
            w_val_kc.data_ptr(), b_val.data_ptr(),
            w_gate_kc.data_ptr(), b_gate.data_ptr(),
            gamma.data_ptr(),
            B, H, W, C, 1 if add_residual else 0,
        )
        return out

    def dwconv7x7(
        self,
        x: torch.Tensor,
        w_kc: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        orig_shape = x.shape
        if x.dim() == 5:
            B, T, H, W, C = x.shape
            x4 = x.reshape(B * T, H, W, C).contiguous()
        else:
            x4 = x.contiguous()
        B4, H, W, C = x4.shape
        out = torch.empty_like(x4)
        b_ptr = bias.data_ptr() if bias is not None else 0
        self.dll.dwconv7x7_nhwc_bf16(
            x4.data_ptr(), out.data_ptr(), w_kc.data_ptr(), b_ptr, B4, H, W, C,
        )
        return out.reshape(orig_shape)

    def qkv_split_norm_rope(
        self,
        qkv: torch.Tensor,
        num_heads: int,
        head_dim: int,
        q_norm_w: Optional[torch.Tensor],
        k_norm_w: Optional[torch.Tensor],
        norm_eps: float,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        BT, N = qkv.shape[0], qkv.shape[1]
        qkv_c = qkv.contiguous()
        q = torch.empty((BT, num_heads, N, head_dim), dtype=torch.bfloat16)
        k = torch.empty((BT, num_heads, N, head_dim), dtype=torch.bfloat16)
        v = torch.empty((BT, num_heads, N, head_dim), dtype=torch.bfloat16)
        cos_f = cos.to(dtype=torch.float32).contiguous() if cos is not None else None
        sin_f = sin.to(dtype=torch.float32).contiguous() if sin is not None else None
        self.dll.qkv_split_norm_rope_bf16(
            qkv_c.data_ptr(),
            q.data_ptr(), k.data_ptr(), v.data_ptr(),
            q_norm_w.data_ptr() if q_norm_w is not None else 0,
            k_norm_w.data_ptr() if k_norm_w is not None else 0,
            float(norm_eps),
            cos_f.data_ptr() if cos_f is not None else 0,
            sin_f.data_ptr() if sin_f is not None else 0,
            BT, N, num_heads, head_dim,
        )
        return q, k, v

    def depatchify_overlap_add(
        self,
        patches_bf16: torch.Tensor,
        bias_f32: Optional[torch.Tensor],
        B: int,
        H: int,
        W: int,
        C_out: int,
        r: int,
        k: int,
    ) -> torch.Tensor:
        out = torch.empty((B, C_out, H * r, W * r), dtype=torch.float32)
        b_ptr = bias_f32.data_ptr() if bias_f32 is not None else 0
        self.dll.depatchify_overlap_add_bf16(
            patches_bf16.contiguous().data_ptr(),
            b_ptr, out.data_ptr(), B, H, W, C_out, r, k,
        )
        return out

    def conv2d_npu(
        self,
        x_nchw: torch.Tensor,
        b_view,
        bias_f32: Optional[torch.Tensor],
        C_in: int,
        C_out: int,
        k: int,
        stride: int,
        pad: int,
        K_pad: int,
        N_pad: int,
    ) -> torch.Tensor:
        """Compute Conv2d(k, stride, pad) via AVX-512 im2col into A_dev + NPU2 ATB GEMM."""
        orig_dtype = x_nchw.dtype
        x_bf16 = x_nchw.to(torch.bfloat16).contiguous() if orig_dtype != torch.bfloat16 else x_nchw.contiguous()
        B, C, H, W = x_bf16.shape
        H_out = (H + 2 * pad - k) // stride + 1
        W_out = (W + 2 * pad - k) // stride + 1
        M = B * H_out * W_out

        out_nhwc = torch.empty((M, C_out), dtype=torch.bfloat16)
        bias_ptr = bias_f32.data_ptr() if bias_f32 is not None else 0

        max_rows_a = (self.MAX_SCRATCH_BF16 // K_pad // 512) * 512
        max_rows_c = (self.MAX_SCRATCH_BF16 // N_pad // 512) * 512
        m_chunk_limit = max(512, min(max_rows_a, max_rows_c))
        M_pad_total = _align_up(M, 512)
        if M_pad_total <= m_chunk_limit:
            m_step = M
        else:
            n_chunks = math.ceil(M / m_chunk_limit)
            m_step = min(m_chunk_limit, _align_up(math.ceil(M / n_chunks), 512))

        m_step_pad = _align_up(m_step, 512)
        self._ensure_gemm_scratch(
            m_step_pad * K_pad,
            m_step_pad * N_pad,
        )
        gemm_kernel = self._get_gemm_kernel()
        o_base_ptr = out_nhwc.data_ptr()

        for m0 in range(0, M, m_step):
            mc = min(m_step, M - m0)
            mc_pad = _align_up(mc, 512)
            a_sub = self._A_dev.subview(0, (mc_pad * K_pad,))
            c_sub = self._C_dev.subview(0, (mc_pad * N_pad,))

            a_np = a_sub.numpy_view()
            self.dll.im2col_bf16_pad(
                x_bf16.data_ptr(), a_np.ctypes.data,
                B, C_in, H, W, k, stride, pad, m0, mc, mc_pad, K_pad,
            )
            gemm_kernel(a_sub, b_view, c_sub, M=mc_pad, K=K_pad, N=N_pad)
            self.stats["gemm_calls"] += 1

            c_np = c_sub.numpy()
            dst_ptr = o_base_ptr + m0 * C_out * 2
            self.dll.copy_unpad_bias_bf16(c_np.ctypes.data, dst_ptr, bias_ptr, mc, C_out, N_pad)

        out = out_nhwc.view(B, H_out, W_out, C_out).permute(0, 3, 1, 2).contiguous()
        return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)

    def swin3d_qkv_window_norm_rope_f32(
        self,
        qkv_nthwc: torch.Tensor,
        Hp: int,
        Wp: int,
        win: int,
        num_heads: int,
        head_dim: int,
        q_norm_w: Optional[torch.Tensor],
        k_norm_w: Optional[torch.Tensor],
        norm_eps: float,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, W, _ = qkv_nthwc.shape
        nW_total = B * (Hp // win) * (Wp // win)
        N_tok = T * win * win
        q = torch.empty((nW_total, num_heads, N_tok, head_dim), dtype=torch.float32)
        k = torch.empty((nW_total, num_heads, N_tok, head_dim), dtype=torch.float32)
        v = torch.empty((nW_total, num_heads, N_tok, head_dim), dtype=torch.float32)
        cos_f = cos.to(dtype=torch.float32).contiguous() if cos is not None else None
        sin_f = sin.to(dtype=torch.float32).contiguous() if sin is not None else None
        self.dll.swin3d_qkv_window_norm_rope_f32(
            qkv_nthwc.contiguous().data_ptr(),
            q.data_ptr(), k.data_ptr(), v.data_ptr(),
            q_norm_w.data_ptr() if q_norm_w is not None else 0,
            k_norm_w.data_ptr() if k_norm_w is not None else 0,
            float(norm_eps),
            cos_f.data_ptr() if cos_f is not None else 0,
            sin_f.data_ptr() if sin_f is not None else 0,
            B, T, H, W, Hp, Wp, win, num_heads, head_dim,
        )
        return q, k, v

    def swin3d_gate_unpartition_bf16(
        self,
        attn_f32: torch.Tensor,
        gate_sig_f32: torch.Tensor,
        B: int,
        T: int,
        H: int,
        W: int,
        Hp: int,
        Wp: int,
        win: int,
        num_heads: int,
        head_dim: int,
    ) -> torch.Tensor:
        out = torch.empty((B, T, H, W, num_heads * head_dim), dtype=torch.bfloat16)
        self.dll.swin3d_gate_unpartition_bf16(
            attn_f32.contiguous().data_ptr(),
            gate_sig_f32.contiguous().data_ptr(),
            out.data_ptr(),
            B, T, H, W, Hp, Wp, win, num_heads, head_dim,
        )
        return out

    def gather_rows_f32(self, src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        src_c = src.contiguous()
        idx_c = idx.to(dtype=torch.int64).contiguous()
        n_idx = int(idx_c.numel())
        row_elems = src_c.numel() // src_c.shape[0]
        dst = torch.empty((n_idx, *src_c.shape[1:]), dtype=torch.float32)
        self.dll.gather_rows_f32(src_c.data_ptr(), dst.data_ptr(), idx_c.data_ptr(), n_idx, row_elems)
        return dst

    def scatter_rows_f32(self, src: torch.Tensor, dst: torch.Tensor, idx: torch.Tensor) -> None:
        src_c = src.contiguous()
        idx_c = idx.to(dtype=torch.int64).contiguous()
        n_idx = int(idx_c.numel())
        row_elems = src_c.numel() // src_c.shape[0]
        self.dll.scatter_rows_f32(src_c.data_ptr(), dst.data_ptr(), idx_c.data_ptr(), n_idx, row_elems)

    def gather_win_tok_f32(self, src: torch.Tensor, win_idx: torch.Tensor, tok_idx: torch.Tensor) -> torch.Tensor:
        src_c = src.contiguous()
        w_c = win_idx.to(dtype=torch.int64).contiguous()
        t_c = tok_idx.to(dtype=torch.int64).contiguous()
        _, H, N_tok, D = src_c.shape
        n_win = int(w_c.numel())
        n_tok = int(t_c.numel())
        dst = torch.empty((n_win, H, n_tok, D), dtype=torch.float32)
        self.dll.gather_win_tok_f32(
            src_c.data_ptr(), dst.data_ptr(), w_c.data_ptr(), n_win, t_c.data_ptr(), n_tok, H, N_tok, D,
        )
        return dst

    def scatter_win_tok_f32(self, src: torch.Tensor, dst: torch.Tensor, win_idx: torch.Tensor, tok_idx: torch.Tensor) -> None:
        src_c = src.contiguous()
        w_c = win_idx.to(dtype=torch.int64).contiguous()
        t_c = tok_idx.to(dtype=torch.int64).contiguous()
        _, H, N_tok, D = dst.shape
        n_win = int(w_c.numel())
        n_tok = int(t_c.numel())
        self.dll.scatter_win_tok_f32(
            src_c.data_ptr(), dst.data_ptr(), w_c.data_ptr(), n_win, t_c.data_ptr(), n_tok, H, N_tok, D,
        )

    def conv2d_npu_ksplit(
        self,
        x_nchw: torch.Tensor,
        slices: list,
        bias_f32: Optional[torch.Tensor],
        C_in: int,
        C_out: int,
        k: int,
        stride: int,
        pad: int,
        N_pad: int,
    ) -> torch.Tensor:
        """Large-K Conv2d (e.g. Downsample4 K=32768) split across channel slices <= 16384."""
        orig_dtype = x_nchw.dtype
        x_bf16 = x_nchw.to(torch.bfloat16).contiguous() if orig_dtype != torch.bfloat16 else x_nchw.contiguous()
        B, _, H, W = x_bf16.shape
        H_out = (H + 2 * pad - k) // stride + 1
        W_out = (W + 2 * pad - k) // stride + 1
        M = B * H_out * W_out

        max_k_pad = max(sl[3] for sl in slices)
        max_rows_a = (self.MAX_SCRATCH_BF16 // max_k_pad // 512) * 512
        max_rows_c = (self.MAX_SCRATCH_BF16 // N_pad // 512) * 512
        m_chunk_limit = max(512, min(max_rows_a, max_rows_c))
        M_pad_total = _align_up(M, 512)
        if M_pad_total <= m_chunk_limit:
            m_step = M
        else:
            n_chunks = math.ceil(M / m_chunk_limit)
            m_step = min(m_chunk_limit, _align_up(math.ceil(M / n_chunks), 512))

        self._ensure_gemm_scratch(
            min(M_pad_total, m_step) * max_k_pad,
            min(M_pad_total, m_step) * N_pad,
        )
        gemm_kernel = self._get_gemm_kernel()
        accum = torch.empty((M, C_out), dtype=torch.float32)
        out_nhwc = torch.empty((M, C_out), dtype=torch.bfloat16)

        for si, (c_start, c_count, b_view, K_pad) in enumerate(slices):
            for m0 in range(0, M, m_step):
                mc = min(m_step, M - m0)
                mc_pad = _align_up(mc, 512)
                a_sub = self._A_dev.subview(0, (mc_pad * K_pad,))
                c_sub = self._C_dev.subview(0, (mc_pad * N_pad,))
                a_np = a_sub.numpy_view()
                self.dll.im2col_cslice_bf16_pad(
                    x_bf16.data_ptr(), a_np.ctypes.data,
                    B, C_in, c_start, c_count, H, W, k, stride, pad, m0, mc, mc_pad, K_pad,
                )
                gemm_kernel(a_sub, b_view, c_sub, M=mc_pad, K=K_pad, N=N_pad)
                self.stats["gemm_calls"] += 1
                c_np = c_sub.numpy()
                acc_ptr = accum.data_ptr() + m0 * C_out * 4
                self.dll.accum_unpad_bf16_to_f32(
                    c_np.ctypes.data, acc_ptr, mc, C_out, N_pad, 1 if si == 0 else 0,
                )

        b_ptr = bias_f32.data_ptr() if bias_f32 is not None else 0
        self.dll.f32_add_bias_to_bf16(accum.data_ptr(), out_nhwc.data_ptr(), b_ptr, M, C_out)
        out = out_nhwc.view(B, H_out, W_out, C_out).permute(0, 3, 1, 2).contiguous()
        return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)

    def rope_bf16(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        out = x.contiguous().clone()
        N, D = out.shape[-2], out.shape[-1]
        BH = out.numel() // (N * D)
        cos_f = cos.to(dtype=torch.float32).contiguous()
        sin_f = sin.to(dtype=torch.float32).contiguous()
        self.dll.rope_inplace_bf16(out.data_ptr(), cos_f.data_ptr(), sin_f.data_ptr(), BH, N, D)
        return out


_GLOBAL_RUNTIME: Optional[NpuRuntime] = None


def get_npu_runtime() -> NpuRuntime:
    global _GLOBAL_RUNTIME
    if _GLOBAL_RUNTIME is None:
        _GLOBAL_RUNTIME = NpuRuntime()
    return _GLOBAL_RUNTIME


def npu_available() -> bool:
    if not _DLL_PATH.is_file():
        return False
    try:
        from corridorkey.npu_portable import portable_npu_available
        if portable_npu_available():
            return True
    except Exception:
        pass
    try:
        import aie.iron as iron
        dev = iron.get_current_device()
        return dev is not None
    except Exception:
        return False
