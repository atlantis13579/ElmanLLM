#include "kernel.cuh"

#include <climits>
#include <stdexcept>

namespace elman {
namespace {
constexpr int kThreads = 256;
constexpr int kMaximumChoices = 9;

__device__ void insert_candidate(float value, int id, float* values, int* ids, int count) {
  for (int i = 0; i < count; ++i) {
    if (value > values[i] || (value == values[i] && id < ids[i])) {
      for (int j = count - 1; j > i; --j) {
        values[j] = values[j - 1];
        ids[j] = ids[j - 1];
      }
      values[i] = value;
      ids[i] = id;
      break;
    }
  }
}

__global__ void beam_topk(float* output, const float* logits, int vocabulary, int count) {
  __shared__ float local_values[kThreads * kMaximumChoices];
  __shared__ int local_ids[kThreads * kMaximumChoices];
  __shared__ float reductions[kThreads];
  const int thread = int(threadIdx.x);
  const float* row = logits + size_t(blockIdx.x) * vocabulary;
  float maximum = -INFINITY;
  for (int i = thread; i < vocabulary; i += kThreads) maximum = fmaxf(maximum, row[i]);
  reductions[thread] = maximum;
  __syncthreads();
  for (int stride = kThreads / 2; stride; stride /= 2) {
    if (thread < stride) reductions[thread] = fmaxf(reductions[thread], reductions[thread + stride]);
    __syncthreads();
  }
  maximum = reductions[0];
  float* values = local_values + thread * kMaximumChoices;
  int* ids = local_ids + thread * kMaximumChoices;
  for (int i = 0; i < count; ++i) {
    values[i] = -INFINITY;
    ids[i] = INT_MAX;
  }
  float sum = 0;
  for (int i = thread; i < vocabulary; i += kThreads) {
    const float value = row[i];
    sum += expf(value - maximum);
    insert_candidate(value, i, values, ids, count);
  }
  reductions[thread] = sum;
  __syncthreads();
  for (int stride = kThreads / 2; stride; stride /= 2) {
    if (thread < stride) reductions[thread] += reductions[thread + stride];
    __syncthreads();
  }
  if (thread == 0) {
    float best[kMaximumChoices];
    int best_ids[kMaximumChoices];
    for (int i = 0; i < count; ++i) {
      best[i] = -INFINITY;
      best_ids[i] = INT_MAX;
    }
    for (int i = 0; i < kThreads; ++i)
      for (int j = 0; j < count; ++j)
        insert_candidate(local_values[i * kMaximumChoices + j], local_ids[i * kMaximumChoices + j],
                         best, best_ids, count);
    const float normalizer = maximum + logf(reductions[0]);
    for (int i = 0; i < count; ++i) {
      const size_t offset = (size_t(blockIdx.x) * count + i) * 2;
      output[offset] = best[i] - normalizer;
      output[offset + 1] = float(best_ids[i]);
    }
  }
}
} // namespace

void launch_translation_beam_topk_cuda(uint32_t* out, const uint32_t* a, const uint32_t*,
                                       const uint32_t*, const KernelParams& p) {
  const int count = p.attribute(0);
  if (p.input_rank(KernelInput::A) != 2 || p.output_rank() != 3 ||
      p.input_dtype(KernelInput::A) != int(DType::Float32) || p.output_dtype() != int(DType::Float32) ||
      count < 1 || count > kMaximumChoices || p.output_shape(1) != count ||
      p.output_shape(2) != 2 || p.input_shape(KernelInput::A, 0) != p.output_shape(0) ||
      p.input_shape(KernelInput::A, 1) < count)
    throw std::invalid_argument("translation_beam_topk: invalid dimensions or dtype");
  if (!p.output_shape(0)) return;
  beam_topk<<<p.output_shape(0), kThreads, 0, current_cuda_stream()>>>(
      reinterpret_cast<float*>(out), reinterpret_cast<const float*>(a),
      p.input_shape(KernelInput::A, 1), count);
  const auto error = cudaGetLastError();
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace elman
