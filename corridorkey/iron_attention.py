"""Fused, unmasked attention with online softmax on the AIE array."""
from collections import Counter
from math import ceil, prod
from time import perf_counter

import aie.iron as iron
from aie.dialects import arith
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernels import mha
from aie.ir import IntegerType
from ml_dtypes import bfloat16
import numpy as np


ROWS = 4
COLS = 8
QUERY_TILE = 16
KEY_TILE = 32
QUERY_CHUNK = 8192


def partition_attention(model, domain, engine_id, *, stage2=False):
    """Fuse long, unmasked attention whose scores have no other consumers."""
    from onnx import TensorProto, helper, shape_inference

    if not any(item.domain in {"", "ai.onnx"} and item.version >= 13
               for item in model.opset_import):
        return 0
    graph = model.graph
    # Infer ranks and value shapes without copying the exported weight payload.
    shadow = helper.make_graph(graph.node, graph.name, graph.input, graph.output,
                               value_info=graph.value_info)
    for tensor in graph.initializer:
        item = shadow.initializer.add()
        if tensor.data_type == TensorProto.FLOAT and prod(tensor.dims) > 4096:
            item.name = tensor.name
            item.data_type = tensor.data_type
            item.dims.extend(tensor.dims)
        else:
            item.CopyFrom(tensor)
    probe = helper.make_model(shadow, opset_imports=model.opset_import, ir_version=model.ir_version)
    inferred = shape_inference.infer_shapes(probe).graph
    values = {value.name: value.type.tensor_type
              for value in (*inferred.input, *inferred.value_info, *inferred.output)}

    def float_shape(name):
        value = values.get(name)
        if value is not None and value.elem_type == TensorProto.FLOAT and value.HasField("shape"):
            return tuple(dim.dim_value for dim in value.shape.dim)
        return ()

    nodes = list(graph.node)
    # Stage 2 pre-blocks 0 and 4 are both FullSpatialBlock2D at the same
    # resolution. The exporter loses the token extent after the first block.
    stage2_geometry = next(
        (float_shape(node.input[1]) for node in nodes
         if stage2 and node.name == "/stage/pre_blocks.0/attn/MatMul_1"
         and node.op_type == "MatMul"),
        (),
    )
    producers = {name: i for i, node in enumerate(nodes) for name in node.output if name}
    uses = Counter(name for node in nodes for name in node.input)
    uses.update(value.name for value in graph.output)
    removed = set()
    fused = 0
    for pv in nodes:
        if pv.domain not in {"", "ai.onnx"} or pv.op_type != "MatMul":
            continue
        value = float_shape(pv.input[1])
        if (stage2 and pv.name == "/stage/pre_blocks.4/attn/MatMul_1"
                and value == (0, 0, 0, 0)):
            value = stage2_geometry
        if len(value) != 4 or value[2] < QUERY_CHUNK or value[3] not in {64, 80, 96}:
            continue
        probs_name = pv.input[0]
        softmax_id = producers.get(probs_name)
        if softmax_id is None or uses[probs_name] != 1:
            continue
        softmax = nodes[softmax_id]
        axis = next((a.i for a in softmax.attribute if a.name == "axis"), -1)
        if softmax.op_type != "Softmax" or softmax.domain not in {"", "ai.onnx"} or axis not in {-1, 3}:
            continue
        scores_name = softmax.input[0]
        qk_id = producers.get(scores_name)
        if qk_id is None or uses[scores_name] != 1:
            continue
        qk = nodes[qk_id]
        if qk.op_type != "MatMul" or qk.domain not in {"", "ai.onnx"}:
            continue
        q, kt = (float_shape(name) for name in qk.input)
        expected_q = (*value[:2], value[2], value[3])
        expected_k = (*value[:2], value[3], value[2])
        if any(len(actual) != 4 or any(a and b and a != b for a, b in zip(actual, expected))
               for actual, expected in ((q, expected_q), (kt, expected_k))):
            continue
        v = pv.input[1]
        pv.domain = domain
        pv.op_type = "CorridorKeyIronAttention"
        pv.input[:] = [*qk.input, v]
        pv.attribute.append(helper.make_attribute("engine", engine_id))
        removed.update((softmax_id, qk_id))
        fused += 1

    # Remove upstream nodes only after all matching is complete.
    for index in sorted(removed, reverse=True):
        del graph.node[index]
    if fused and not any(item.domain == domain for item in model.opset_import):
        model.opset_import.append(helper.make_opsetid(domain, 1))
    return fused


def _kernel(dim):
    return mha(QUERY_TILE, dim, KEY_TILE, b_col_maj=True, fused=True, causal=False,
               f32_scores=True, accurate_exp2=True)


@iron.jit
def _attention(q: In, kv: In, out: Out, *, dim: CompileTime[int],
               queries: CompileTime[int], keys: CompileTime[int]):
    attend = _kernel(dim)
    query_elems = QUERY_TILE * dim
    key_blocks = ceil(keys / KEY_TILE)
    waves = queries // (ROWS * QUERY_TILE)
    q_ty = np.ndarray[(query_elems,), np.dtype[bfloat16]]
    q_group_ty = np.ndarray[(ROWS * query_elems,), np.dtype[bfloat16]]
    kv_ty = np.ndarray[(KEY_TILE * 2 * dim,), np.dtype[bfloat16]]
    score_ty = np.ndarray[(QUERY_TILE * KEY_TILE,), np.dtype[np.float32]]
    prob_ty = np.ndarray[(QUERY_TILE * KEY_TILE,), np.dtype[bfloat16]]
    acc_ty = np.ndarray[(query_elems,), np.dtype[np.float32]]
    state_ty = np.ndarray[(4 * QUERY_TILE,), np.dtype[np.float32]]
    index_ty = np.ndarray[(3,), np.dtype[np.int32]]
    init = attend.object_file.bind("init_scale_buffer", [state_ty, np.int32])
    finish = attend.object_file.bind("rescale_O", [acc_ty, q_ty, state_ty, np.int32, index_ty])
    scale = float(bfloat16(np.log2(np.e)))

    def core(q_fifo, kv_fifo, out_fifo, init, attend, finish, acc, scores, probs, state, index):
        for _ in range_(waves):
            init(state, QUERY_TILE)
            query = q_fifo.acquire(1)
            for block in range_(key_blocks):
                index[0] = arith.index_cast(IntegerType.get_signless(32), block)
                pair = kv_fifo.acquire(1)
                attend(query, pair, acc, scores, probs, state, index, scale, queries, keys)
                kv_fifo.release(1)
            finish(acc, out_fifo.acquire(1), state, QUERY_TILE, index)
            out_fifo.release(1)
            q_fifo.release(1)

    workers, inputs, pairs, outputs = [], [], [], []
    offsets = [row * query_elems for row in range(ROWS)]
    for col in range(COLS):
        mem = Tile(col, 1)
        shim = Tile(col, 0)
        q_shim = ObjectFifo(q_group_ty, name=f"q{col}")
        kv_shim = ObjectFifo(kv_ty, name=f"kv{col}")
        o_shim = ObjectFifo(q_group_ty, name=f"o{col}")
        q_rows = q_shim.cons().split(offsets, tile=mem, obj_types=[q_ty] * ROWS)
        kv_rows = kv_shim.cons().forward(tile=mem)
        o_rows = o_shim.prod().join(offsets, tile=mem, obj_types=[q_ty] * ROWS)
        inputs.append(q_shim.prod(tile=shim))
        pairs.append(kv_shim.prod(tile=shim))
        outputs.append(o_shim.cons(tile=shim))
        for row in range(ROWS):
            workers.append(Worker(core, [
                q_rows[row].cons(), kv_rows.cons(), o_rows[row].prod(), init, attend, finish,
                Buffer(acc_ty), Buffer(score_ty), Buffer(prob_ty), Buffer(state_ty),
                Buffer(index_ty, initial_value=np.zeros(3, np.int32)),
            ], tile=Tile(col, row + 2)))

    def sequence(q, kv, out, inputs, pairs, outputs):
        q_tap = TensorAccessPattern.full((COLS, queries * dim))
        kv_tap = TensorAccessPattern.full((COLS, key_blocks * KEY_TILE * 2 * dim))
        group = TaskGroup()
        for col in range(COLS):
            outputs[col].drain(out, tap=q_tap[col], wait=True, group=group)
            inputs[col].fill(q, tap=q_tap[col], wait=True, group=group)
            pairs[col].fill(kv, tap=kv_tap[col].repeat(waves), wait=True, group=group)
        group.finish()

    runtime = Runtime(sequence, [q, kv, out, inputs, pairs, outputs])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


def attention(q, kt, v, out, *, profile=False):
    """Compute softmax(Q @ K-transposed) @ V for already-scaled inputs."""
    query_count, dim = q.shape[-2:]
    key_count = v.shape[-2]
    heads = prod(q.shape[:-2])
    q = q.reshape(heads, query_count, dim)
    k = kt.reshape(heads, dim, key_count).transpose(0, 2, 1)
    v = v.reshape(heads, key_count, dim)
    out = out.reshape(heads, query_count, dim)
    key_pad = ceil(key_count / KEY_TILE) * KEY_TILE
    q_layout, kv_layout, o_layout = _kernel(dim).contract.layouts[:3]
    launches = 0
    dispatch_seconds = 0.0
    for head in range(0, heads, COLS):
        count = min(COLS, heads - head)
        kv = np.zeros((COLS, key_pad, 2 * dim), dtype=bfloat16)
        kv[:count, :key_count, :dim] = k[head:head + count]
        kv[:count, :key_count, dim:] = v[head:head + count]
        packed_kv = kv_layout.encode(kv.reshape(-1, KEY_TILE, 2 * dim))
        kv_device = iron.tensor(packed_kv.ravel(), device="npu")
        for start in range(0, query_count, QUERY_CHUNK):
            stop = min(start + QUERY_CHUNK, query_count)
            length = stop - start
            query_pad = ceil(length / (ROWS * QUERY_TILE)) * ROWS * QUERY_TILE
            queries = np.zeros((COLS, query_pad, dim), dtype=bfloat16)
            queries[:count, :length] = q[head:head + count, start:stop]
            packed_q = q_layout.encode(queries.reshape(-1, QUERY_TILE, dim))
            q_device = iron.tensor(packed_q.ravel(), device="npu")
            result = iron.zeros((COLS * query_pad * dim,), dtype=bfloat16, device="npu")
            started = perf_counter() if profile else 0.0
            _attention(q_device, kv_device, result, dim=dim, queries=query_pad, keys=key_count)
            if profile:
                dispatch_seconds += perf_counter() - started
            launches += 1
            decoded = o_layout.decode(result.numpy(), calls=COLS * query_pad // QUERY_TILE)
            out[head:head + count, start:stop] = decoded.reshape(COLS, query_pad, dim)[:count, :length]
    return launches, dispatch_seconds
