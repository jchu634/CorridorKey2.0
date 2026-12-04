# Tiling follows the MLIR-AIE whole-array matmul example.
# Copyright (C) 2024-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Whole-array IRON GEMM for the dense ONNX projections."""
import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Buffer, CompileTime, DispatchTime, In, ObjectFifo, Out, Program, Runtime,
    TaskGroup, Worker, WorkerRuntimeBarrier,
)
from aie.iron.controlflow import range_
from aie.iron.kernels import mm, zero
from ml_dtypes import bfloat16
import numpy as np


TILE_M = 32
TILE_K = 64
TILE_N = 32
AIE_ROWS = 4
ROW_BLOCK = TILE_M * AIE_ROWS


@iron.jit
def dense_gemm(a: In, b: In, c: Out, *,
               M: DispatchTime[np.int32], K: DispatchTime[np.int32], N: DispatchTime[np.int32],
               cols: CompileTime[int]):
    m, k, n = TILE_M, TILE_K, TILE_N
    matmul = mm(m, k, n, bfloat16, np.float32)
    clear = zero(m * n, np.float32)
    dims = matmul.stream_dims
    a_tile = np.ndarray[(m, k), np.dtype[bfloat16]]
    b_tile = np.ndarray[(k, n), np.dtype[bfloat16]]
    c_tile = np.ndarray[(m, n), np.dtype[np.float32]]
    col_tile = np.ndarray[(ROW_BLOCK, n), np.dtype[np.float32]]
    params_ty = np.ndarray[(2,), np.dtype[np.int32]]

    a_shim = [ObjectFifo(a_tile, name=f"a_shim_{row}") for row in range(AIE_ROWS)]
    b_shim = [ObjectFifo(b_tile, name=f"b_shim_{col}") for col in range(cols)]
    c_shim = [ObjectFifo(col_tile, name=f"c_shim_{col}", to_stream=dims.C)
              for col in range(cols)]
    a_rows = [fifo.cons().forward(name=f"a_row_{row}", to_stream=dims.A)
              for row, fifo in enumerate(a_shim)]
    b_cols = [fifo.cons().forward(name=f"b_col_{col}", to_stream=dims.B)
              for col, fifo in enumerate(b_shim)]
    c_cols = [fifo.prod().join([row * m * n for row in range(AIE_ROWS)],
                              obj_types=[c_tile] * AIE_ROWS,
                              names=[f"c_tile_{row}_{col}" for row in range(AIE_ROWS)])
              for col, fifo in enumerate(c_shim)]

    def multiply(lhs, rhs, dst, params, ready, clear, matmul):
        ready.wait_for_value(1)
        k_tiles, out_tiles = params[0], params[1]
        ready.release_with_value(1)
        for _ in range_(out_tiles):
            accum = dst.acquire(1)
            clear(accum)
            for _ in range_(k_tiles):
                block_a, block_b = lhs.acquire(1), rhs.acquire(1)
                matmul(block_a, block_b, accum)
                lhs.release(1)
                rhs.release(1)
            dst.release(1)

    workers = []
    controls = []
    for row in range(AIE_ROWS):
        for col in range(cols):
            params = Buffer(params_ty, name=f"params_{row}_{col}", use_write_rtp=True)
            ready = WorkerRuntimeBarrier()
            controls.append((params, ready))
            workers.append(Worker(multiply, [a_rows[row].cons(), b_cols[col].cons(),
                                             c_cols[col][row].prod(), params, ready, clear, matmul],
                                  stack_size=0xD00))

    def sequence(lhs, rhs, dst, M, K, N, a_handles, b_handles, c_handles):
        col_blocks = N // (n * cols)
        for params, ready in controls:
            params[0] = K // k
            params[1] = (M // ROW_BLOCK) * col_blocks
            ready.set(1)

        a_tiles = (TensorAccessPattern.full((M, K)).tile((m, k))
                   .repeat(col_blocks).permute((1, 0, 2, 3, 4)))
        b_tiles = TensorAccessPattern.full((K, N)).tile((k, n)).permute((1, 0, 2, 3))
        c_tiles = TensorAccessPattern.full((M, N)).tile((ROW_BLOCK, n))
        for row, group in TaskGroup.pipelined(M // ROW_BLOCK, depth=4):
            for col in range(cols):
                c_handles[col].drain(dst, tap=c_tiles[row, col::cols], wait=True, group=group)
                if col < AIE_ROWS:
                    a_handles[col].fill(lhs, tap=a_tiles[row * AIE_ROWS + col], wait=True, group=group)
                b_handles[col].fill(rhs, tap=b_tiles[col::cols], wait=True, group=group)

    runtime = Runtime(sequence, [a, b, c, M, K, N, [fifo.prod() for fifo in a_shim],
                                 [fifo.prod() for fifo in b_shim], [fifo.cons() for fifo in c_shim]])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()
