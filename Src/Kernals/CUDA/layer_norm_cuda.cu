#include "kernel.cuh"
#include "row_reduce.cuh"

namespace elman {
namespace {
constexpr int threads = 128;
__global__ void layer_norm_rows(uint32_t* out, const uint32_t* a, const uint32_t* b,
                                const uint32_t* c, int length, KernelParams p) {
  __shared__ float scratch[threads];
  const int base = int(blockIdx.x) * length;
  float sum = 0;
  for (int j = threadIdx.x; j < length; j += threads) sum += READ_A(base + j);
  const float mean = row_reduce<false>(sum, scratch) / float(length);
  float squares = 0;
  for (int j = threadIdx.x; j < length; j += threads) {
    const float delta = READ_A(base + j) - mean;
    squares += __fmul_rn(delta, delta);
  }
  const float variance = row_reduce<false>(squares, scratch) / float(length);
  const float inverse = rsqrtf(variance + float_attribute(p, kernal_attr::normalization::kEpsilon));
  const bool has_weight = p.input_rank(KernelInput::B) >= 0;
  const bool has_bias = p.input_rank(KernelInput::C) >= 0;
  for (int j = threadIdx.x; j < length; j += threads) {
    const int i = base + j;
    float value = (READ_A(i) - mean) * inverse;
    if (has_weight) {
      value = __fmul_rn(value, READ_B(j));
    }
    if (has_bias) {
      value = __fadd_rn(value, READ_C(j));
    }
    WRITE_OUTPUT(i, value);
  }
}

__global__ void layer_norm_sequential_rows(uint32_t* out, const uint32_t* a,
                                           const uint32_t* b, const uint32_t* c,
                                           int length, KernelParams p) {
  __shared__ float shared_mean;
  __shared__ float shared_inv_std;
  const int base = int(blockIdx.x) * length;
  if (threadIdx.x == 0) {
    float average = 0.0f;
    for (int j = 0; j < length; ++j) {
      average += READ_A(base + j);
    }
    average /= float(length);
    float variance = 0.0f;
    for (int j = 0; j < length; ++j) {
      const float difference = READ_A(base + j) - average;
      variance += difference * difference;
    }
    variance /= float(length);
    shared_mean = average;
    shared_inv_std = 1.0f / EL_SQRT(variance + float_attribute(p, kernal_attr::normalization::kEpsilon));
  }
  __syncthreads();
  const float average = shared_mean;
  const float inv_std = shared_inv_std;
  const bool has_weight = p.input_rank(KernelInput::B) >= 0;
  const bool has_bias = p.input_rank(KernelInput::C) >= 0;
  for (int j = int(threadIdx.x); j < length; j += int(blockDim.x)) {
    const int i = base + j;
    float value = (READ_A(i) - average) * inv_std;
    if (has_weight) {
      value *= READ_B(j);
    }
    if (has_bias) {
      value += READ_C(j);
    }
    WRITE_OUTPUT(i, value);
  }
}
} // namespace
void launch_layer_norm_cuda(uint32_t* out, const uint32_t* a, const uint32_t* b,
                            const uint32_t* c, const KernelParams& p) {
  if (p.output_count() > 0) {
    const int rank = p.input_rank(KernelInput::A);
    int length = 1;
    for (int axis = rank - p.attribute(kernal_attr::normalization::kTrailingDimensions); axis < rank; ++axis) {
      length *= p.input_shape(KernelInput::A, axis);
    }
    const int rows = p.output_count() / length;
    if (length >= 128 && p.output_dtype() == int(DType::Float32)) {
      layer_norm_rows<<<rows, threads, 0, current_cuda_stream()>>>(out, a, b, c, length, p);
      return;
    }
    const int block_threads = length < 256 ? (length > 32 ? 64 : 32) : 256;
    layer_norm_sequential_rows<<<rows, block_threads, 0, current_cuda_stream()>>>(
        out, a, b, c, length, p);
  }
}
}  // namespace elman
