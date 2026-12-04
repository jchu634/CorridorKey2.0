// ONNX Runtime adapter for the Python IRON dispatcher. ORT owns every tensor.
#include <onnxruntime_c_api.h>

#include <array>
#include <exception>
#include <memory>
#include <mutex>
#include <vector>

namespace {
using Dispatch = int (*)(const char*, const float*, const float*, float*,
                         size_t, size_t, size_t, char*, size_t);
using AttentionDispatch = int (*)(const char*, const float*, const float*, const float*, float*,
                             const int64_t*, const int64_t*,
                             char*, size_t);
Dispatch dispatch = nullptr;
AttentionDispatch attention_dispatch = nullptr;

struct Kernel {
    const OrtApi& api;
    std::vector<char> engine;
};

struct OrtFailure {
    OrtStatus* status;
};

void check(OrtStatus* status) {
    if (status) throw OrtFailure{status};
}

OrtStatus* ORT_API_CALL create(const OrtCustomOp*, const OrtApi* api,
                               const OrtKernelInfo* info, void** result) noexcept {
    try {
        size_t size = 0;
        check(api->KernelInfoGetAttribute_string(info, "engine", nullptr, &size));
        auto kernel = std::make_unique<Kernel>(Kernel{*api, std::vector<char>(size)});
        check(api->KernelInfoGetAttribute_string(info, "engine", kernel->engine.data(), &size));
        *result = kernel.release();
        return nullptr;
    } catch (const OrtFailure& failure) {
        return failure.status;
    } catch (const std::exception& error) {
        return api->CreateStatus(ORT_FAIL, error.what());
    }
}

std::vector<int64_t> shape(const OrtApi& api, const OrtValue* value, size_t* elements = nullptr) {
    OrtTensorTypeAndShapeInfo* raw = nullptr;
    check(api.GetTensorTypeAndShape(value, &raw));
    std::unique_ptr<OrtTensorTypeAndShapeInfo, decltype(api.ReleaseTensorTypeAndShapeInfo)>
        info(raw, api.ReleaseTensorTypeAndShapeInfo);
    size_t rank = 0;
    check(api.GetDimensionsCount(raw, &rank));
    std::vector<int64_t> dims(rank);
    check(api.GetDimensions(raw, dims.data(), rank));
    if (elements) check(api.GetTensorShapeElementCount(raw, elements));
    return dims;
}

OrtStatus* ORT_API_CALL compute(void* state, OrtKernelContext* ctx) noexcept {
    const auto& kernel = *static_cast<Kernel*>(state);
    const auto& api = kernel.api;
    try {
        const OrtValue *lhs = nullptr, *rhs = nullptr;
        check(api.KernelContext_GetInput(ctx, 0, &lhs));
        check(api.KernelContext_GetInput(ctx, 1, &rhs));
        size_t lhs_elements = 0;
        auto output_shape = shape(api, lhs, &lhs_elements);
        const auto weights_shape = shape(api, rhs);
        if (output_shape.empty() || weights_shape.size() != 2 || weights_shape[0] <= 0 ||
            weights_shape[1] <= 0 || output_shape.back() != weights_shape[0]) {
            return api.CreateStatus(ORT_INVALID_ARGUMENT, "Invalid IRON MatMul shapes");
        }
        const size_t k = weights_shape[0], n = weights_shape[1], rows = lhs_elements / k;
        output_shape.back() = weights_shape[1];
        OrtValue* out = nullptr;
        check(api.KernelContext_GetOutput(ctx, 0, output_shape.data(), output_shape.size(), &out));
        if (rows == 0) return nullptr;

        // SDK 1.20 exposes both input and output buffers through GetTensorMutableData.
        void *a = nullptr, *b = nullptr, *c = nullptr;
        check(api.GetTensorMutableData(const_cast<OrtValue*>(lhs), &a));
        check(api.GetTensorMutableData(const_cast<OrtValue*>(rhs), &b));
        check(api.GetTensorMutableData(out, &c));
        std::array<char, 1024> error{};
        if (dispatch(kernel.engine.data(), static_cast<const float*>(a),
                     static_cast<const float*>(b), static_cast<float*>(c), rows, k, n,
                     error.data(), error.size())) {
            return api.CreateStatus(ORT_FAIL, error.data());
        }
        return nullptr;
    } catch (const OrtFailure& failure) {
        return failure.status;
    } catch (const std::exception& error) {
        return api.CreateStatus(ORT_FAIL, error.what());
    }
}

float* tensor_data(const OrtApi& api, const OrtValue* tensor) {
    void* raw = nullptr;
    check(api.GetTensorMutableData(const_cast<OrtValue*>(tensor), &raw));
    return static_cast<float*>(raw);
}

OrtStatus* ORT_API_CALL compute_attention(void* state, OrtKernelContext* ctx) noexcept {
    const auto& kernel = *static_cast<Kernel*>(state);
    const auto& api = kernel.api;
    try {
        const OrtValue *query = nullptr, *key_transposed = nullptr, *value = nullptr;
        check(api.KernelContext_GetInput(ctx, 0, &query));
        check(api.KernelContext_GetInput(ctx, 1, &key_transposed));
        check(api.KernelContext_GetInput(ctx, 2, &value));
        const auto q = shape(api, query);
        const auto k = shape(api, key_transposed);
        const auto v = shape(api, value);
        if (q.size() != 4 || k.size() != 4 || v.size() != 4 ||
            q[0] != v[0] || q[1] != v[1] || q[3] != v[3] ||
            k[0] != v[0] || k[1] != v[1] || k[2] != v[3] || k[3] != v[2] ||
            q[2] < 1 || v[2] < 1 || (q[3] != 64 && q[3] != 80 && q[3] != 96)) {
            return api.CreateStatus(ORT_INVALID_ARGUMENT, "Unsupported IRON attention shapes");
        }
        OrtValue* out = nullptr;
        check(api.KernelContext_GetOutput(ctx, 0, q.data(), q.size(), &out));
        if (q[0] == 0 || q[1] == 0) return nullptr;
        std::array<char, 1024> error{};
        if (attention_dispatch(kernel.engine.data(), tensor_data(api, query),
                               tensor_data(api, key_transposed), tensor_data(api, value),
                               tensor_data(api, out), q.data(), v.data(),
                               error.data(), error.size())) {
            return api.CreateStatus(ORT_FAIL, error.data());
        }
        return nullptr;
    } catch (const OrtFailure& failure) {
        return failure.status;
    } catch (const std::exception& error) {
        return api.CreateStatus(ORT_FAIL, error.what());
    }
}

const OrtCustomOp op = [] {
    OrtCustomOp result{};
    result.version = ORT_API_VERSION;
    result.GetName = [](const OrtCustomOp*) { return "CorridorKeyIronMatMul"; };
    result.GetExecutionProviderType = [](const OrtCustomOp*) -> const char* { return nullptr; };
    result.GetInputTypeCount = [](const OrtCustomOp*) -> size_t { return 2; };
    result.GetOutputTypeCount = [](const OrtCustomOp*) -> size_t { return 1; };
    result.GetInputType = result.GetOutputType = [](const OrtCustomOp*, size_t) {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    };
    result.KernelDestroy = [](void* p) { delete static_cast<Kernel*>(p); };
    result.GetInputCharacteristic = result.GetOutputCharacteristic = [](const OrtCustomOp*, size_t) {
        return INPUT_OUTPUT_REQUIRED;
    };
    result.GetInputMemoryType = [](const OrtCustomOp*, size_t) { return OrtMemTypeDefault; };
    result.CreateKernelV2 = create;
    result.KernelComputeV2 = compute;
    return result;
}();

const OrtCustomOp attention_op = [] {
    auto result = op;
    result.GetName = [](const OrtCustomOp*) { return "CorridorKeyIronAttention"; };
    result.GetInputTypeCount = [](const OrtCustomOp*) -> size_t { return 3; };
    result.KernelComputeV2 = compute_attention;
    return result;
}();
}  // namespace

extern "C" __declspec(dllexport) void SetIronDispatch(Dispatch callback) {
    dispatch = callback;
}

extern "C" __declspec(dllexport) void SetIronAttentionDispatch(AttentionDispatch callback) {
    attention_dispatch = callback;
}

extern "C" __declspec(dllexport) OrtStatus* ORT_API_CALL RegisterCustomOps(
    OrtSessionOptions* options, const OrtApiBase* base) {
    const auto* api = base->GetApi(ORT_API_VERSION);
    if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL, "IRON requires a compatible ORT runtime");
    if (!dispatch) return api->CreateStatus(ORT_FAIL, "IRON dispatch callback was not initialized");
    // ORT borrows the domain for as long as any of its sessions use it.
    static std::mutex mutex;
    static OrtCustomOpDomain* domain = nullptr;
    std::lock_guard<std::mutex> lock(mutex);
    if (!domain) {
        OrtCustomOpDomain* candidate = nullptr;
        if (auto* status = api->CreateCustomOpDomain("corridorkey.iron", &candidate)) return status;
        if (auto* status = api->CustomOpDomain_Add(candidate, &op)) {
            api->ReleaseCustomOpDomain(candidate);
            return status;
        }
        if (attention_dispatch) {
            if (auto* status = api->CustomOpDomain_Add(candidate, &attention_op)) {
                api->ReleaseCustomOpDomain(candidate);
                return status;
            }
        }
        domain = candidate;
    }
    return api->AddCustomOpDomain(options, domain);
}
