"""Run fixed-shape ONNX graphs with the native MIGraphX C API."""
from contextlib import ExitStack
import ctypes as ct
import os
from pathlib import Path

import numpy as np


_Handle = ct.c_void_p
_Out = ct.POINTER(_Handle)
_Size = ct.c_size_t
_String = ct.c_char_p


class Migraphx:
    def __init__(self, bin_dir: Path, rocm_bin: Path):
        if os.name != "nt":
            raise RuntimeError("The native MIGraphX loader expects Windows DLLs.")
        with ExitStack() as resources:
            for directory in dict.fromkeys((bin_dir.resolve(), rocm_bin.resolve())):
                resources.enter_context(os.add_dll_directory(str(directory)))
            self.dll = ct.CDLL(str(bin_dir.resolve() / "migraphx_c.dll"))
            self._resources = resources.pop_all()

    def call(self, name, types, *args):
        function = getattr(self.dll, f"migraphx_{name}")
        function.restype = ct.c_int
        function.argtypes = types
        status = function(*args)
        if status:
            raise RuntimeError(f"MIGraphX {name} failed (status {status}). See native diagnostics above.")

    def output(self, name, types, *args, result_type=_Handle):
        result = result_type()
        self.call(name, (ct.POINTER(result_type), *types), ct.byref(result), *args)
        return result

    def owned(self, stack, kind, name=None, types=(), args=()):
        handle = self.output(name or f"{kind}_create", types, *args)
        stack.callback(self.call, f"{kind}_destroy", (_Handle,), handle)
        return handle

    def shape(self, handle):
        dims = ct.POINTER(_Size)()
        strides = ct.POINTER(_Size)()
        size = _Size()
        signature = (ct.POINTER(ct.POINTER(_Size)), ct.POINTER(_Size), _Handle)
        self.call("shape_lengths", signature, ct.byref(dims), ct.byref(size), handle)
        self.call("shape_strides", signature, ct.byref(strides), ct.byref(size), handle)
        dtype = self.output("shape_type", (_Handle,), handle, result_type=ct.c_int).value
        # These bundles use ONNX float32 for every graph input and output.
        if dtype != 4:  # migraphx_shape_float_type in MIGraphX 2.19
            raise RuntimeError(f"Expected a float32 MIGraphX tensor, got datatype {dtype}.")
        return tuple(dims[:size.value]), tuple(s * 4 for s in strides[:size.value])

    def close(self):
        self._resources.close()


class MigraphxSession:
    def __init__(self, runtime: Migraphx, path: Path):
        self.runtime = runtime
        with ExitStack() as resources, ExitStack() as setup:
            options = runtime.owned(setup, "onnx_options")
            self.program = runtime.owned(resources, "program", "parse_onnx",
                                         (_String, _Handle), (os.fsencode(path), options))
            target = runtime.owned(setup, "target", types=(_String,), args=(b"gpu",))
            compile_options = runtime.owned(setup, "compile_options")
            runtime.call("compile_options_set_offload_copy", (_Handle, ct.c_bool),
                         compile_options, True)
            runtime.call("compile_options_set_fast_math", (_Handle, ct.c_bool),
                         compile_options, False)
            runtime.call("program_compile", (_Handle, _Handle, _Handle),
                         self.program, target, compile_options)
            self.shapes = runtime.owned(resources, "program_parameter_shapes",
                                        "program_get_parameter_shapes", (_Handle,), (self.program,))
            self._resources = resources.pop_all()

    def run(self, inputs):
        mx = self.runtime
        with ExitStack() as call:
            params = mx.owned(call, "program_parameters")
            for name, value in inputs.items():
                key = name.encode("ascii")
                # The shape is borrowed from the session's parameter-shape map.
                shape = mx.output("program_parameter_shapes_get", (_Handle, _String),
                                  self.shapes, key)
                dims, strides = mx.shape(shape)
                if value.shape != dims or value.dtype != np.float32:
                    raise ValueError(f"Invalid {name} input. Expected float32 {dims}, got {value.dtype} {value.shape}.")
                # NumPy may choose different strides on length-one axes.
                if any(n > 1 and a != b for n, a, b in zip(dims, strides, value.strides, strict=True)):
                    raise ValueError(f"Unexpected MIGraphX input layout for {name}.")
                argument = mx.owned(call, "argument", types=(_Handle, _Handle),
                                    args=(shape, value.ctypes.data))
                mx.call("program_parameters_add", (_Handle, _String, _Handle), params, key, argument)
            results = mx.owned(call, "arguments", "program_run", (_Handle, _Handle),
                               (self.program, params))
            count = mx.output("arguments_size", (_Handle,), results, result_type=_Size).value
            outputs = []
            for index in range(count):
                # Both handles borrow storage from results, which outlives the copy.
                arg = mx.output("arguments_get", (_Handle, _Size), results, index)
                shape = mx.output("argument_shape", (_Handle,), arg)
                dims, strides = mx.shape(shape)
                data = mx.output("argument_buffer", (_Handle,), arg)
                size = mx.output("shape_bytes", (_Handle,), shape, result_type=_Size).value
                buffer = (ct.c_ubyte * size).from_address(data.value)
                outputs.append(np.ndarray(dims, np.float32, buffer=buffer, strides=strides).copy())
            return outputs

    def close(self):
        self._resources.close()
