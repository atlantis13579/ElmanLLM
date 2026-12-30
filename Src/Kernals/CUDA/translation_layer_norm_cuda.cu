#include "kernel.cuh"

#include <algorithm>
#include <stdexcept>

namespace elman {
namespace {
__device__ float reduce_translation_row(const uint32_t* a, KernelParams p, float* partial,
                                        int row, int rows, int length, bool shared_row,
                                        float center, bool square) {
  const int lane = int(threadIdx.x), warp = int(threadIdx.y), width = int(blockDim.x);
  const int first = shared_row ? lane + warp * width : lane;
  const int step = shared_row ? width * int(blockDim.y) : width;
  float accum[4] = {0, 0, 0, 0};
  if (row < rows) {
    for (int group = first; group < length / 4; group += step) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float value = READ_A(row * length + group * 4 + j);
        if (square) {
          const float delta = __fsub_rn(value, center);
          value = __fmul_rn(delta, delta);
        }
        accum[j] = __fadd_rn(accum[j], value);
      }
    }
  }
  float value = ((accum[0] + accum[1]) + accum[2]) + accum[3];
  const int address = warp * width + lane;
  if (shared_row) {
    partial[address] = value;
    for (int offset = int(blockDim.y) / 2; offset > 0; offset >>= 1) {
      __syncthreads();
      if (warp < offset) {
        value += partial[address + offset * width];
        partial[address] = value;
      }
    }
    __syncthreads();
  }
  if (width > 32) {
    partial[address] = value;
    for (int offset = width / 2; offset >= 32; offset >>= 1) {
      __syncthreads();
      if (lane < offset) {
        value += partial[address + offset];
        partial[address] = value;
      }
    }
  }
  __syncthreads();
  const int total_threads = width * int(blockDim.y);
  const unsigned mask = total_threads < 32 ? ((1u << total_threads) - 1u) : 0xffffffffu;
  const int lanes = width < 32 ? width : 32;
  for (int offset = 1; offset < lanes; offset <<= 1) {
    value += __shfl_down_sync(mask, value, offset, lanes);
  }
  return __fmul_rn(value, 1.0f / float(length));
}

__global__ void translation_layer_norm_rows(uint32_t* out, const uint32_t* a,
                                            const uint32_t* b, const uint32_t* c,
                                            KernelParams p, int length, int rows,
                                            bool shared_row) {
  __shared__ float partial[512], means[512], inverses[512];
  const int lane = int(threadIdx.x), warp = int(threadIdx.y), width = int(blockDim.x);
  const int row = shared_row ? int(blockIdx.x) : int(blockIdx.x * blockDim.y + threadIdx.y);
  const int first = shared_row ? lane + warp * width : lane;
  const int step = shared_row ? width * int(blockDim.y) : width;
  const int slot = shared_row ? 0 : warp;

  const float average = reduce_translation_row(a, p, partial, row, rows, length, shared_row, 0.f, false);
  if (lane == 0 && (!shared_row || warp == 0)) means[slot] = average;
  __syncthreads();

  const float variance = reduce_translation_row(a, p, partial, row, rows, length,
                                                shared_row, means[slot], true);
  if (lane == 0 && (!shared_row || warp == 0))
    inverses[slot] = rsqrtf(__fadd_rn(variance, float_attribute(p, 0)));
  __syncthreads();

  if (row < rows) {
    const float mean = means[slot], inverse = inverses[slot];
    for (int j = first; j < length; j += step) {
      const int i = row * length + j;
      const float centered = __fsub_rn(READ_A(i), mean);
      const float normalized = __fmul_rn(centered, inverse);
      const float weighted = __fmul_rn(normalized, READ_B(j));
      WRITE_OUTPUT(i, __fadd_rn(weighted, READ_C(j)));
    }
  }
}
} // namespace

void launch_translation_layer_norm_cuda(uint32_t* out, const uint32_t* a,
                                        const uint32_t* b, const uint32_t* c,
                                        const KernelParams& p) {
  const int rank = p.input_rank(KernelInput::A);
  const int length = rank > 0 ? p.input_shape(KernelInput::A, rank - 1) : 0;
  if (rank < 1 || length < 128 || length > 8192 || length % 4 != 0 ||
      p.output_dtype() != int(DType::Float16) ||
      p.input_dtype(KernelInput::A) != int(DType::Float16) ||
      p.input_dtype(KernelInput::B) != int(DType::Float16) ||
      p.input_dtype(KernelInput::C) != int(DType::Float16) ||
      p.input_rank(KernelInput::B) != 1 || p.input_rank(KernelInput::C) != 1 ||
      p.input_shape(KernelInput::B, 0) != length ||
      p.input_shape(KernelInput::C, 0) != length ||
      p.output_count() % length != 0)
    throw std::invalid_argument("translation_layer_norm: invalid shape or dtype");
  const int rows = p.output_count() / length;
  if (!rows) return;
  auto power = [](int value) { int result = 1; while (result <= value / 2 && result < 512) result *= 2; return result; };
  const int columns = power(length / 4), row_power = power(rows);
  int width = std::min(columns, 32);
  const int height = std::min(row_power, 512 / width);
  width = std::min(columns, 512 / height);
  const int threshold = std::min(height * 16, 256);
  const bool shared_row = (length + width - 1) / width >= threshold;
  const int grid = shared_row ? rows : (rows + height - 1) / height;
  translation_layer_norm_rows<<<grid, dim3(width, height), 0, current_cuda_stream()>>>(
      out, a, b, c, p, length, rows, shared_row);
  const auto error = cudaGetLastError();
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace elman
