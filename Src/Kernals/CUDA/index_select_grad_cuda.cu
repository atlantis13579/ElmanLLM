#include "kernel.cuh"
#include "Core/AllocationPool.h"
#include <cub/device/device_radix_sort.cuh>
#include <stdexcept>

namespace elman {
namespace {
void check(cudaError_t result) {
  if (result != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(result));
  }
}

__global__ void sequence(int* positions, int count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < unsigned(count)) {
    positions[i] = int(i);
  }
}

// For a short list each warp owns a row fragment. A ballot identifies
// matching positions in input order, avoiding a device sort and scratch.
template<class T>
__global__ void sum_short(T* output, const T* source, const int* ids,
                          int count, int length, int inner, int fragments, int warps) {
  const unsigned warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (warp >= unsigned(warps)) {
    return;
  }
  const int lane = threadIdx.x % 32;
  const int first = int(warp) / fragments % count;
  const int batch = int(warp) / fragments / count;
  const int col = (int(warp) % fragments) * 32 + lane;
  const int key = ids[first];
  if (unsigned(key) >= unsigned(length)) {
    return;
  }
  T total = 0;
  for (int base = 0; base < count; base += 32) {
    const int index = base + lane;
    unsigned matches = __ballot_sync(0xffffffffu, index < count && ids[index] == key);
    if (matches && base + __ffs(matches) - 1 < first) {
      return;
    }
    while (matches) {
      const int j = base + __ffs(matches) - 1;
      if (col < inner) {
        total += source[(batch * count + j) * inner + col];
      }
      matches &= matches - 1;
    }
  }
  if (col < inner) {
    output[(batch * length + key) * inner + col] = total;
  }
}

// Stable radix order lets a single writer accumulate a whole run in the
// original token order. Only rows touched by the input are visited.
template <class T>
__global__ void sum_runs(T* output, const T* source, const int* keys, const int* positions,
                         int count, int length, int inner, int elements) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= unsigned(elements)) {
    return;
  }
  const int first = int(i) / inner % count;
  const int key = keys[first];
  if (unsigned(key) >= unsigned(length) || (first && keys[first - 1] == key)) {
    return;
  }
  const int batch = int(i) / inner / count;
  const int col = int(i) % inner;
  T total = 0;
  for (int j = first; j < count && keys[j] == key; ++j) {
    total += source[(batch * count + positions[j]) * inner + col];
  }
  output[(batch * length + key) * inner + col] = total;
}
}  // namespace

void launch_index_select_grad_cuda(uint32_t* out, const uint32_t* a, const uint32_t* b,
                                   const uint32_t*, const KernelParams& p) {
  if (!p.output_count()) {
    return;
  }
  const bool wide = p.output_dtype() == int(DType::Float64);
  const cudaStream_t stream = current_cuda_stream();
  check(cudaMemsetAsync(out, 0, size_t(p.output_count()) * (wide ? sizeof(double) : sizeof(float)), stream));
  const int count = p.input_shape(KernelInput::B, 0);
  if (!count) {
    return;
  }
  const int axis = p.attribute(kernal_attr::indexing::kAxis);
  const int length = p.output_shape(axis);
  int inner = 1;
  for (int d = axis + 1; d < p.output_rank(); ++d) {
    inner *= p.output_shape(d);
  }
  const int elements = p.output_count() / length * count;
  const int* ids = reinterpret_cast<const int*>(b);
  if (count <= 128) {
    const int fragments = 1 + (inner - 1) / 32;
    const int warps = elements / inner * fragments;
    const unsigned blocks = (unsigned(warps) + 7) / 8;
    if (wide) {
      sum_short<<<blocks, 256, 0, stream>>>(reinterpret_cast<double*>(out), reinterpret_cast<const double*>(a),
                                          ids, count, length, inner, fragments, warps);
    } else {
      sum_short<<<blocks, 256, 0, stream>>>(reinterpret_cast<float*>(out), reinterpret_cast<const float*>(a),
                                          ids, count, length, inner, fragments, warps);
    }
    check(cudaGetLastError());
    return;
  }
  const BufferPtr storage = backend_workspace(Backend::CUDA, size_t(count) * 3 * sizeof(int));
  int* positions = static_cast<int*>(storage->raw_pointer());
  int* sorted = positions + count;
  int* keys = sorted + count;
  sequence<<<(unsigned(count) + 255u) / 256u, 256, 0, stream>>>(positions, count);
  size_t bytes = 0;
  check(cub::DeviceRadixSort::SortPairs(nullptr, bytes, ids, keys, positions, sorted, count, 0, 32, stream));
  const BufferPtr scratch = backend_workspace(Backend::CUDA, bytes);
  check(cub::DeviceRadixSort::SortPairs(scratch->raw_pointer(), bytes, ids, keys, positions, sorted, count, 0, 32, stream));
  const unsigned blocks = (unsigned(elements) + 255u) / 256u;
  if (wide) {
    sum_runs<<<blocks, 256, 0, stream>>>(reinterpret_cast<double*>(out), reinterpret_cast<const double*>(a),
                                        keys, sorted, count, length, inner, elements);
  } else {
    sum_runs<<<blocks, 256, 0, stream>>>(reinterpret_cast<float*>(out), reinterpret_cast<const float*>(a),
                                        keys, sorted, count, length, inner, elements);
  }
  check(cudaGetLastError());
}
}  // namespace elman
