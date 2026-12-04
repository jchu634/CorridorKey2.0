"""Zero-SDK portable AMD XDNA2 (NPU2) runtime for CorridorKey 2.0.

Uses corridorkey/npu_xrt.dll (linked directly against the Windows AMD NPU
driver's C:\\Windows\\System32\\xrt_coreutil.dll) and pre-compiled kernels in
corridorkey/npu_prebuilt/ (xclbin + dispatch DLLs).

Requires NO mlir-aie, NO llvm-aie/Peano, NO Visual Studio, NO xrt_sdk, and NO
pyxrt (works on any Python 3.x version).
"""

from __future__ import annotationsCa

import ctypes
import math
import operator
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np

_PKG_DIR = Path(__file__).resolve().parent
_XRT_DLL_PATH = _PKG_DIR / "npu_xrt.dll"
_PREBUILT_DIR = _PKG_DIR / "npu_prebuilt"

_REQUIRED_PREBUILT = (
    "gemm.xclbin",
    "gemm_dispatch.dll",
    "attn64.xclbin",
    "attn64_dispatch.dll",
    "attn80.xclbin",
    "attn80_dispatch.dll",
    "attn96.xclbin",
    "attn96_dispatch.dll",
)

_SCALAR_C_TYPES: dict[str, type] = {
    "bool": ctypes.c_bool,
    "int8_t": ctypes.c_int8,
    "uint8_t": ctypes.c_uint8,
    "int16_t": ctypes.c_int16,
    "uint16_t": ctypes.c_uint16,
    "int32_t": ctypes.c_int32,
    "uint32_t": ctypes.c_uint32,
    "int64_t": ctypes.c_int64,
    "uint64_t": ctypes.c_uint64,
    "size_t": ctypes.c_size_t,
}

_XRT_LIB: Optional[ctypes.CDLL] = None
_XRT_DEV: Optional[ctypes.c_void_p] = None


def _load_xrt_dll() -> ctypes.CDLL:
    global _XRT_LIB
    if _XRT_LIB is not None:
        return _XRT_LIB
    if not _XRT_DLL_PATH.is_file():
        raise FileNotFoundError(
            f"Portable XRT wrapper not found at {_XRT_DLL_PATH}. "
            "Run .\\scripts\\build_npu_xrt.ps1 on a dev machine to build it."
        )
    if os.name == "nt":
        # Ensure System32\AMD is searchable if needed
        amd_dir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "AMD"
        if amd_dir.is_dir():
            os.add_dll_directory(str(amd_dir))
    lib = ctypes.CDLL(str(_XRT_DLL_PATH))

    lib.npu_xrt_last_error.argtypes = []
    lib.npu_xrt_last_error.restype = ctypes.c_char_p

    lib.npu_xrt_open.argtypes = [ctypes.c_int]
    lib.npu_xrt_open.restype = ctypes.c_void_p

    lib.npu_xrt_close.argtypes = [ctypes.c_void_p]
    lib.npu_xrt_close.restype = None

    lib.npu_xrt_bo_alloc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.npu_xrt_bo_alloc.restype = ctypes.c_void_p

    lib.npu_xrt_bo_free.argtypes = [ctypes.c_void_p]
    lib.npu_xrt_bo_free.restype = None

    lib.npu_xrt_bo_sync_to_device.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.npu_xrt_bo_sync_to_device.restype = ctypes.c_int

    lib.npu_xrt_bo_sync_from_device.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.npu_xrt_bo_sync_from_device.restype = ctypes.c_int

    lib.npu_xrt_load_kernel.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.npu_xrt_load_kernel.restype = ctypes.c_void_p

    lib.npu_xrt_free_kernel.argtypes = [ctypes.c_void_p]
    lib.npu_xrt_free_kernel.restype = None

    lib.npu_xrt_run_kernel3.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ]
    lib.npu_xrt_run_kernel3.restype = ctypes.c_int

    _XRT_LIB = lib
    return lib


def _last_err(lib: ctypes.CDLL) -> str:
    msg = lib.npu_xrt_last_error()
    return msg.decode("utf-8", "replace") if msg else "unknown XRT error"


def get_portable_device(device_index: int = 0) -> ctypes.c_void_p:
    global _XRT_DEV
    if _XRT_DEV is not None:
        return _XRT_DEV
    lib = _load_xrt_dll()
    dev = lib.npu_xrt_open(int(device_index))
    if not dev:
        raise RuntimeError(f"npu_xrt_open({device_index}) failed: {_last_err(lib)}")
    _XRT_DEV = ctypes.c_void_p(dev)
    return _XRT_DEV


def portable_artifacts_present() -> bool:
    if not _XRT_DLL_PATH.is_file():
        return False
    return all((_PREBUILT_DIR / name).is_file() for name in _REQUIRED_PREBUILT)


def portable_npu_available() -> bool:
    if os.environ.get("CORRIDORKEY_NPU_FORCE_JIT", "").strip() in ("1", "true", "yes"):
        return False
    if not portable_artifacts_present():
        return False
    try:
        get_portable_device(0)
        return True
    except Exception:
        return False


class _BoOwner:
    def __init__(self, lib: ctypes.CDLL, dev: ctypes.c_void_p, nbytes: int):
        self._lib = lib
        self.nbytes = int(nbytes)
        host_ptr = ctypes.c_void_p(0)
        bo = lib.npu_xrt_bo_alloc(dev, self.nbytes, ctypes.byref(host_ptr))
        if not bo:
            raise RuntimeError(f"npu_xrt_bo_alloc({nbytes}) failed: {_last_err(lib)}")
        self.handle = ctypes.c_void_p(bo)
        self.host_addr = int(host_ptr.value)

    def __del__(self):
        h = getattr(self, "handle", None)
        if h and h.value:
            try:
                self._lib.npu_xrt_bo_free(h)
            except Exception:
                pass
            self.handle = ctypes.c_void_p(0)


class PortableXrtTensor:
    """Drop-in replacement for IRON's XRTTensor backed by npu_xrt.dll."""

    def __init__(
        self,
        owner: _BoOwner,
        shape: tuple[int, ...],
        dtype,
        byte_offset: int = 0,
    ):
        self._owner = owner
        self._shape = tuple(int(s) for s in shape)
        self._dtype = np.dtype(dtype)
        self._byte_offset = int(byte_offset)
        self._numel = math.prod(self._shape)
        self._nbytes = self._numel * self._dtype.itemsize
        self._synced_to_npu = False

    @classmethod
    def zeros(cls, shape: tuple[int, ...], dtype) -> "PortableXrtTensor":
        lib = _load_xrt_dll()
        dev = get_portable_device(0)
        dt = np.dtype(dtype)
        nbytes = math.prod(int(s) for s in shape) * dt.itemsize
        owner = _BoOwner(lib, dev, nbytes)
        return cls(owner, shape, dt, byte_offset=0)

    def numel(self) -> int:
        return self._numel

    def subview(self, byte_offset: int, shape: tuple[int, ...]) -> "PortableXrtTensor":
        return PortableXrtTensor(
            self._owner,
            shape,
            self._dtype,
            byte_offset=self._byte_offset + int(byte_offset),
        )

    def numpy_view(self) -> np.ndarray:
        self._synced_to_npu = False
        buf = (ctypes.c_uint8 * self._nbytes).from_address(
            self._owner.host_addr + self._byte_offset
        )
        return np.frombuffer(buf, dtype=self._dtype).reshape(self._shape)

    def numpy(self) -> np.ndarray:
        self.to("cpu")
        return self.numpy_view()

    def to(self, device: str) -> "PortableXrtTensor":
        lib = self._owner._lib
        if device == "npu":
            rc = lib.npu_xrt_bo_sync_to_device(
                self._owner.handle, self._nbytes, self._byte_offset
            )
            if rc != 0:
                raise RuntimeError(f"BO sync_to_device failed: {_last_err(lib)}")
            self._synced_to_npu = True
        elif device == "cpu":
            rc = lib.npu_xrt_bo_sync_from_device(
                self._owner.handle, self._nbytes, self._byte_offset
            )
            if rc != 0:
                raise RuntimeError(f"BO sync_from_device failed: {_last_err(lib)}")
        else:
            raise ValueError(f"Unsupported device: {device!r}")
        return self


class PortableDispatchBridge:
    """Minimal ctypes loader for pre-compiled IRON dispatch-*.dll files."""

    def __init__(self, dll_path: Path, dispatch_params: list[str]):
        self._lib = ctypes.CDLL(str(dll_path))
        abi_fn = self._lib.dispatch_abi
        abi_fn.restype = ctypes.c_char_p
        abi_fn.argtypes = []
        abi_raw = abi_fn()
        if not abi_raw:
            raise RuntimeError(f"{dll_path} returned empty dispatch_abi()")
        c_types = [s.strip() for s in abi_raw.decode("ascii").split(",") if s.strip()]
        if len(c_types) != len(dispatch_params):
            raise RuntimeError(
                f"{dll_path} ABI mismatch: got {c_types}, expected {dispatch_params}"
            )
        self._arg_spec = [(name, _SCALAR_C_TYPES[ct]) for name, ct in zip(dispatch_params, c_types)]
        self._lib.dispatch_generate.restype = ctypes.c_int64
        self._lib.dispatch_generate.argtypes = [
            *(ctype for _, ctype in self._arg_spec),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
        ]

    def generate(self, kwargs: dict[str, Any]) -> np.ndarray:
        ordered = [ctype(operator.index(kwargs[name])) for name, ctype in self._arg_spec]
        out_ptr = ctypes.POINTER(ctypes.c_uint32)()
        n = self._lib.dispatch_generate(*ordered, ctypes.byref(out_ptr))
        if n <= 0 or not out_ptr:
            raise RuntimeError(f"dispatch_generate failed (status={n}) for {kwargs!r}")
        return np.ctypeslib.as_array(out_ptr, shape=(n,)).copy()


class PortableNpuKernel:
    """Drop-in replacement for IRON's NPUKernel using prebuilt xclbin + dispatch DLL."""

    def __init__(
        self,
        name: str,
        dispatch_params: list[str],
        kernel_name: str = "MLIR_AIE",
    ):
        self._lib = _load_xrt_dll()
        dev = get_portable_device(0)
        xclbin_path = _PREBUILT_DIR / f"{name}.xclbin"
        dispatch_path = _PREBUILT_DIR / f"{name}_dispatch.dll"
        if not xclbin_path.is_file() or not dispatch_path.is_file():
            raise FileNotFoundError(
                f"Missing prebuilt NPU kernel pair for {name!r} in {_PREBUILT_DIR}"
            )
        k = self._lib.npu_xrt_load_kernel(
            dev,
            str(xclbin_path).encode("utf-8"),
            kernel_name.encode("utf-8"),
        )
        if not k:
            raise RuntimeError(f"npu_xrt_load_kernel({xclbin_path}) failed: {_last_err(self._lib)}")
        self._handle = ctypes.c_void_p(k)
        self._bridge = PortableDispatchBridge(dispatch_path, dispatch_params)

    def __del__(self):
        h = getattr(self, "_handle", None)
        if h and h.value:
            try:
                self._lib.npu_xrt_free_kernel(h)
            except Exception:
                pass
            self._handle = ctypes.c_void_p(0)

    def __call__(
        self,
        bo0: PortableXrtTensor,
        bo1: PortableXrtTensor,
        bo2: PortableXrtTensor,
        **kwargs,
    ) -> None:
        if not bo0._synced_to_npu:
            bo0.to("npu")
        if not bo1._synced_to_npu:
            bo1.to("npu")
        insts = self._bridge.generate(kwargs)
        insts_ptr = insts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        rc = self._lib.npu_xrt_run_kernel3(
            self._handle,
            insts_ptr,
            insts.size,
            bo0._owner.handle, bo0._byte_offset, bo0._nbytes,
            bo1._owner.handle, bo1._byte_offset, bo1._nbytes,
            bo2._owner.handle, bo2._byte_offset, bo2._nbytes,
        )
        if rc != 0:
            raise RuntimeError(f"npu_xrt_run_kernel3 failed (rc={rc}): {_last_err(self._lib)}")
