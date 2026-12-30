#include "Backends/CudaSubmission.h"
#include "Core/CommandGraph.h"
#include "Inference/LLM/RoutedMLP.h"
#include "Core/Device.h"
#include "Core/Graph.h"
#include "Core/AllocationPool.h"
#include "Core/Memory.h"
#include "Fusion/Fusion.h"
#include "Kernals/CUDA/kernel.cuh"
#include "Kernals/affine_quantization.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <stdexcept>

namespace elman::detail {
struct CudaExpertTable {
    BufferPtr descriptors;
    std::vector<BufferPtr> storage;
    int count, hidden, intermediate, device;
    DType dtype;
};

namespace {
struct Matrix {
    const uint32_t* data;
    const uint32_t* scales;
    const uint32_t* zeros;
    int group_size, scale_stride, zero_stride;
    bool scale_broadcast, zero_broadcast;
    DType storage, scale_type, zero_type;
};

void check(bool valid) {
    if (!valid) {
        throw std::invalid_argument("Invalid CUDA expert operands");
    }
}

const uint32_t* retain(CudaExpertTable& table, const Tensor& t) {
    check(t.backend() == Backend::CUDA && t.device() == table.device && !t.requires_grad());
    table.storage.push_back(t.node()->value);
    return static_cast<const uint32_t*>(t.node()->value->raw_pointer());
}

Matrix describe(CudaExpertTable& table, const ProjectionWeight& w, int rows, int columns) {
    Matrix result{};
    if (!w.affine.defined()) {
        check(w.dense.shape() == Shape{rows, columns} && w.dense.dtype() == table.dtype);
        result.data = retain(table, w.dense);
        return result;
    }
    const QuantizedTensor& q = w.affine;
    q.validate();
    check(q.shape() == Shape{rows, columns});
    result.storage = q.storage_dtype();
    result.group_size = q.group_size();
    result.data = retain(table, q.codes());
    const Tensor& scale = q.scales();
    const Tensor& zero = q.zero_points();
    result.scale_type = scale.dtype();
    result.zero_type = zero.dtype();
    result.scales = retain(table, scale);
    result.zeros = retain(table, zero);
    result.scale_stride = scale.shape().size() == 2 && scale.shape()[0] > 1 ? scale.shape()[1] : 0;
    result.zero_stride = zero.shape().size() == 2 && zero.shape()[0] > 1 ? zero.shape()[1] : 0;
    result.scale_broadcast = scale.shape().empty() || scale.shape().back() == 1;
    result.zero_broadcast = zero.shape().empty() || zero.shape().back() == 1;
    return result;
}

__device__ float load(const uint32_t* x, int index, int dtype) {
    return elman_cuda_decode(elman_cuda_load(x, index, dtype), dtype);
}
__device__ float rounded(float x, int dtype) {
    return elman_cuda_decode(elman_cuda_encode(x, dtype), dtype);
}
__device__ float weight(const Matrix& m, int row, int col, int width, int dtype) {
    const int index = row * width + col;
    if (!m.scales) {
        return load(m.data, index, dtype);
    }
    const int group = col / m.group_size;
    const int si = row * m.scale_stride + (m.scale_broadcast ? 0 : group);
    const int zi = row * m.zero_stride + (m.zero_broadcast ? 0 : group);
    const int64_t zero = m.zero_type == DType::Int32 ? reinterpret_cast<const int32_t*>(m.zeros)[zi] :
                                                       reinterpret_cast<const int64_t*>(m.zeros)[zi];
    const int64_t code = quantized_code(m.data, index, m.storage) - zero;
    const float value = m.scale_type == DType::Float64 ?
        float(double(code) * reinterpret_cast<const double*>(m.scales)[si]) : float(code) * load(m.scales, si, int(m.scale_type));
    return rounded(value, dtype);
}

// Every warp works on a selected (token, expert, output row). The gate
// and up projections share one activation read and never leave registers.
template<bool gate>
__global__ void project(const Matrix* table, int experts, const int32_t* ids, int top_k,
                        const uint32_t* input, uint32_t* output, int width, int height, int count, int dtype) {
    const int index = int(blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    if (index >= count) {
        return;
    }
    const int slot = index / height, row = index % height;
    const int id = ids[slot];
    if (unsigned(id) >= unsigned(experts)) {
        // Never mix a stale value from a previous tile into the result.
        if (threadIdx.x % 32 == 0) {
            elman_cuda_store(output, index, elman_cuda_encode(0.f, dtype), dtype);
        }
        return;
    }
    const Matrix* matrices = table + 3 * id;
    const int lane = threadIdx.x % 32;
    const int base = (gate ? slot / top_k : slot) * width;
    float a = 0, b = 0;
    for (int64_t col = lane; col < width; col += 32) {
        const float x = load(input, base + int(col), dtype);
        a += x * weight(matrices[gate ? 0 : 2], row, int(col), width, dtype);
        if constexpr (gate) {
            b += x * weight(matrices[1], row, int(col), width, dtype);
        }
    }
    for (int offset = 16; offset; offset /= 2) {
        a += __shfl_down_sync(0xffffffffu, a, offset);
        if constexpr (gate) {
            b += __shfl_down_sync(0xffffffffu, b, offset);
        }
    }
    if (!lane) {
        if constexpr (gate) {
            a = rounded(a, dtype);
            a = rounded(a / (1.f + expf(-a)), dtype) * rounded(b, dtype);
        }
        elman_cuda_store(output, index, elman_cuda_encode(a, dtype), dtype);
    }
}

__global__ void mix(const uint32_t* values, const float* weights, uint32_t* output,
                    int hidden, int top_k, int count, int dtype) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < unsigned(count)) {
        const int start = int(index) / hidden * top_k;
        float sum = 0;
        for (int k = 0; k < top_k; ++k) {
            sum += weights[start + k] * load(values, (start + k) * hidden + int(index) % hidden, dtype);
        }
        elman_cuda_store(output, int(index), elman_cuda_encode(sum, dtype), dtype);
    }
}
} // namespace

std::shared_ptr<const CudaExpertTable> prepare_experts(const std::vector<ExpertMLP>& experts,
                                                       DType dtype, int hidden, int intermediate) {
    check(!experts.empty() && experts.size() <= INT_MAX / 3 && hidden > 0 && intermediate > 0 &&
          is_compute_float(dtype) && int64_t(hidden) * intermediate <= INT_MAX);
    std::shared_ptr<CudaExpertTable> table = std::make_shared<CudaExpertTable>();
    table->device = current_device(Backend::CUDA);
    table->count = int(experts.size());
    table->hidden = hidden;
    table->intermediate = intermediate;
    table->dtype = dtype;
    std::vector<Matrix> host;
    host.reserve(3 * experts.size());
    fusion::flush();
    for (const ExpertMLP& e : experts) {
        host.push_back(describe(*table, e.gate, intermediate, hidden));
        host.push_back(describe(*table, e.up, intermediate, hidden));
        host.push_back(describe(*table, e.down, hidden, intermediate));
    }
    std::vector<uint8_t> bytes(host.size() * sizeof(Matrix));
    std::memcpy(bytes.data(), host.data(), bytes.size());
    table->descriptors = backend_allocate(Backend::CUDA, bytes.size(), DType::UInt8);
    backend_upload_raw(table->descriptors, bytes);
    return table;
}

Tensor routed_mlp(const CudaExpertTable& table, const Tensor& input, const ExpertRoutes& routes) {
    const Tensor& ids = routes.indices;
    const Tensor& weights = routes.weights;
    check(input.shape().size() == 2 && input.shape()[1] == table.hidden && input.dtype() == table.dtype &&
          routes.experts == table.count && ids.shape().size() == 2 && ids.shape()[0] == input.shape()[0] &&
          ids.shape()[1] > 0 && ids.shape()[1] <= table.count && weights.shape() == ids.shape() &&
          ids.dtype() == DType::Int32 && weights.dtype() == DType::Float32);
    for (const Tensor* t : {&input, &ids, &weights}) {
        check(t->backend() == Backend::CUDA && t->device() == table.device && !t->requires_grad());
    }
    DeviceScope device(Backend::CUDA, table.device);
    const int h = table.hidden, d = table.intermediate, k = ids.shape()[1], tokens = input.shape()[0];
    const int dtype = int(table.dtype);
    const int64_t stride = int64_t(k) * std::max(h, d);
    check(stride <= INT_MAX && input.numel() <= INT_MAX);
    Tensor result = Tensor::zeros(input.shape(), Backend::CUDA, false, table.dtype);
    if (!tokens) {
        return result;
    }
    // Bound temporary activations independently of the prefill length.
    const int tile = std::min(tokens, int(std::max<int64_t>(1, (1 << 20) / stride)));
    const BufferPtr mid = backend_workspace(Backend::CUDA, dtype_storage_bytes(table.dtype, tile * k * d));
    const BufferPtr out = backend_workspace(Backend::CUDA, dtype_storage_bytes(table.dtype, tile * k * h));
    std::vector<BufferPtr> inputs = table.storage;
    inputs.insert(inputs.end(), {table.descriptors, input.node()->value, ids.node()->value, weights.node()->value});
    fusion::flush();
    const BufferPtr desc_buf = table.descriptors;
    const BufferPtr in_buf = input.node()->value;
    const BufferPtr ids_buf = ids.node()->value;
    const BufferPtr weights_buf = weights.node()->value;
    const BufferPtr res_buf = result.node()->value;
    const int expert_count = table.count;
    const DType table_dtype = table.dtype;
    std::function<void()> launch_experts = [=] {
        const cudaStream_t stream = current_cuda_stream();
        const Matrix* matrices = static_cast<const Matrix*>(desc_buf->raw_pointer());
        const int32_t* indices = static_cast<const int32_t*>(ids_buf->raw_pointer());
        const float* scores = static_cast<const float*>(weights_buf->raw_pointer());
        uint32_t* up = static_cast<uint32_t*>(mid->raw_pointer());
        uint32_t* down = static_cast<uint32_t*>(out->raw_pointer());
        for (int start = 0; start < tokens; ) {
            const int n = std::min(tile, tokens - start);
            const size_t offset = dtype_storage_bytes(table_dtype, start * h);
            const uint8_t* x = static_cast<const uint8_t*>(in_buf->raw_pointer()) + offset;
            uint8_t* y = static_cast<uint8_t*>(res_buf->raw_pointer()) + offset;
            project<true><<<(unsigned(n * k * d) + 7) / 8, 256, 0, stream>>>(
                matrices, expert_count, indices + start * k, k, reinterpret_cast<const uint32_t*>(x), up, h, d, n * k * d, dtype);
            project<false><<<(unsigned(n * k * h) + 7) / 8, 256, 0, stream>>>(
                matrices, expert_count, indices + start * k, k, up, down, d, h, n * k * h, dtype);
            mix<<<(unsigned(n * h) + 255) / 256, 256, 0, stream>>>(
                down, scores + start * k, reinterpret_cast<uint32_t*>(y), h, k, n * h, dtype);
            start += n;
        }
    };
    submit_fusion_cuda(inputs, {mid, out, res_buf}, launch_experts);
    if (detail::recording_cuda_graph()) {
        detail::record_custom_cuda_command(res_buf, inputs, {mid, out}, std::move(launch_experts));
    }
    return result;
}
} // namespace elman::detail
