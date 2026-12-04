// Minimal portable XRT C++ wrapper for CorridorKey 2.0 on AMD XDNA2 (NPU2).
// Links dynamically against C:\Windows\System32\xrt_coreutil.dll (shipped with
// the standard AMD NPU driver), eliminating any runtime dependency on pyxrt,
// MLIR-AIE, LLVM-AIE/Peano, Visual Studio, or a specific Python version.

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#ifdef _WIN32
#define NPU_XRT_EXPORT extern "C" __declspec(dllexport)
#else
#define NPU_XRT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

thread_local std::string g_last_error;

void set_error(const char* msg) {
    g_last_error = msg ? msg : "unknown XRT error";
}

struct NpuXrtDevice {
    xrt::device device;
    explicit NpuXrtDevice(int index) : device(static_cast<unsigned int>(index)) {}
};

struct NpuXrtBo {
    xrt::bo bo;
    void* host_ptr = nullptr;
    size_t nbytes = 0;

    NpuXrtBo(xrt::device& dev, size_t sz)
        : bo(dev, sz, xrt::bo::flags::host_only, 0),
          host_ptr(bo.map<void*>()),
          nbytes(sz) {
        if (host_ptr && sz > 0) {
            std::memset(host_ptr, 0, sz);
        }
    }
};

struct NpuXrtKernel {
    NpuXrtDevice* dev = nullptr;
    xrt::xclbin xclbin;
    xrt::hw_context hw_ctx;
    xrt::kernel kernel;
    xrt::bo instr_bo;
    size_t instr_cap_bytes = 0;

    NpuXrtKernel(NpuXrtDevice* d, const char* xclbin_path, const char* kernel_name)
        : dev(d),
          xclbin(std::string(xclbin_path)) {
        dev->device.register_xclbin(xclbin);
        hw_ctx = xrt::hw_context(dev->device, xclbin.get_uuid());
        kernel = xrt::kernel(hw_ctx, std::string(kernel_name ? kernel_name : "MLIR_AIE"));
    }

    void ensure_instr_bo(size_t need_bytes) {
        if (need_bytes <= instr_cap_bytes && instr_cap_bytes > 0) {
            return;
        }
        size_t cap = need_bytes < 4096 ? 4096 : need_bytes;
        instr_bo = xrt::bo(dev->device, cap, xrt::bo::flags::cacheable, kernel.group_id(1));
        instr_cap_bytes = cap;
    }
};

xrt::bo make_sub_bo(NpuXrtBo* b, size_t offset, size_t size) {
    if (offset == 0 && (size == 0 || size == b->nbytes)) {
        return b->bo;
    }
    return xrt::bo(b->bo, size, offset);
}

}  // namespace

NPU_XRT_EXPORT const char* npu_xrt_last_error() {
    return g_last_error.c_str();
}

NPU_XRT_EXPORT void* npu_xrt_open(int device_index) {
    try {
        return new NpuXrtDevice(device_index);
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("unknown exception in npu_xrt_open");
        return nullptr;
    }
}

NPU_XRT_EXPORT void npu_xrt_close(void* handle) {
    delete static_cast<NpuXrtDevice*>(handle);
}

NPU_XRT_EXPORT void* npu_xrt_bo_alloc(void* dev_handle, size_t nbytes, void** out_host_ptr) {
    try {
        auto* dev = static_cast<NpuXrtDevice*>(dev_handle);
        if (!dev || nbytes == 0) {
            set_error("invalid arguments to npu_xrt_bo_alloc");
            return nullptr;
        }
        auto* bo = new NpuXrtBo(dev->device, nbytes);
        if (out_host_ptr) {
            *out_host_ptr = bo->host_ptr;
        }
        return bo;
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("unknown exception in npu_xrt_bo_alloc");
        return nullptr;
    }
}

NPU_XRT_EXPORT void npu_xrt_bo_free(void* bo_handle) {
    delete static_cast<NpuXrtBo*>(bo_handle);
}

NPU_XRT_EXPORT int npu_xrt_bo_sync_to_device(void* bo_handle, size_t size, size_t offset) {
    try {
        auto* bo = static_cast<NpuXrtBo*>(bo_handle);
        if (!bo) {
            set_error("null BO in npu_xrt_bo_sync_to_device");
            return -1;
        }
        size_t sz = (size == 0) ? (bo->nbytes - offset) : size;
        bo->bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, sz, offset);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown exception in npu_xrt_bo_sync_to_device");
        return -1;
    }
}

NPU_XRT_EXPORT int npu_xrt_bo_sync_from_device(void* bo_handle, size_t size, size_t offset) {
    try {
        auto* bo = static_cast<NpuXrtBo*>(bo_handle);
        if (!bo) {
            set_error("null BO in npu_xrt_bo_sync_from_device");
            return -1;
        }
        size_t sz = (size == 0) ? (bo->nbytes - offset) : size;
        bo->bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, sz, offset);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown exception in npu_xrt_bo_sync_from_device");
        return -1;
    }
}

NPU_XRT_EXPORT void* npu_xrt_load_kernel(void* dev_handle, const char* xclbin_path, const char* kernel_name) {
    try {
        auto* dev = static_cast<NpuXrtDevice*>(dev_handle);
        if (!dev || !xclbin_path) {
            set_error("invalid arguments to npu_xrt_load_kernel");
            return nullptr;
        }
        return new NpuXrtKernel(dev, xclbin_path, kernel_name);
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("unknown exception in npu_xrt_load_kernel");
        return nullptr;
    }
}

NPU_XRT_EXPORT void npu_xrt_free_kernel(void* kernel_handle) {
    delete static_cast<NpuXrtKernel*>(kernel_handle);
}

NPU_XRT_EXPORT int npu_xrt_run_kernel3(
    void* kernel_handle,
    const uint32_t* insts,
    size_t n_insts,
    void* bo0_handle, size_t off0, size_t sz0,
    void* bo1_handle, size_t off1, size_t sz1,
    void* bo2_handle, size_t off2, size_t sz2
) {
    try {
        auto* k = static_cast<NpuXrtKernel*>(kernel_handle);
        auto* b0 = static_cast<NpuXrtBo*>(bo0_handle);
        auto* b1 = static_cast<NpuXrtBo*>(bo1_handle);
        auto* b2 = static_cast<NpuXrtBo*>(bo2_handle);
        if (!k || !insts || n_insts == 0 || !b0 || !b1 || !b2) {
            set_error("invalid arguments to npu_xrt_run_kernel3");
            return -1;
        }

        size_t inst_bytes = n_insts * sizeof(uint32_t);
        k->ensure_instr_bo(inst_bytes);
        void* dst = k->instr_bo.map<void*>();
        std::memcpy(dst, insts, inst_bytes);
        k->instr_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, inst_bytes, 0);

        xrt::bo sb0 = make_sub_bo(b0, off0, sz0);
        xrt::bo sb1 = make_sub_bo(b1, off1, sz1);
        xrt::bo sb2 = make_sub_bo(b2, off2, sz2);

        unsigned int opcode = 3;
        auto run = k->kernel(opcode, k->instr_bo, static_cast<uint32_t>(n_insts), sb0, sb1, sb2);
        auto state = run.wait();
        if (state != ERT_CMD_STATE_COMPLETED) {
            set_error("XRT kernel execution did not complete normally");
            return static_cast<int>(state);
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown exception in npu_xrt_run_kernel3");
        return -1;
    }
}
