#include "kernel.cuh"
#include "Kernals/expert_math.h"

namespace elman {
namespace {
__global__ void log_sigmoid_cuda(float* out, const float* input, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = expert_log_sigmoid(input[i]);
    }
}

__global__ void expert_pair_cuda(float* out, const float* input, const uint32_t* b, KernelParams p) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int count = p.output_count() / 2, width = p.input_shape(KernelInput::A, 2);
    if (i < count) {
        const bool raw = p.input_rank(KernelInput::B) < 0 || READ_INT_B(0) != 0;
        expert_pair(input + i * width, width, raw, p.attribute(0) != 0, out[i], out[i + count]);
    }
}
} // namespace

void launch_log_sigmoid_cuda(uint32_t* out, const uint32_t* a, const uint32_t*,
                             const uint32_t*, const KernelParams& p) {
    const unsigned count = p.output_count();
    if (count) {
        log_sigmoid_cuda<<<(count + 255u) / 256u, 256, 0, current_cuda_stream()>>>(
            reinterpret_cast<float*>(out), reinterpret_cast<const float*>(a), count);
    }
}

void launch_expert_pair_cuda(uint32_t* out, const uint32_t* a, const uint32_t* b,
                             const uint32_t*, const KernelParams& p) {
    const unsigned count = p.output_count() / 2;
    if (count) {
        expert_pair_cuda<<<(count + 255u) / 256u, 256, 0, current_cuda_stream()>>>(
            reinterpret_cast<float*>(out), reinterpret_cast<const float*>(a), b, p);
    }
}
} // namespace elman
