#include "kernel.cuh"

#include "Kernals/product_math.h"

namespace elman {
__global__ void kernel_reduce_grad_cuda(uint32_t* out, const uint32_t* a,
                                        const uint32_t* b, const uint32_t* c,
                                        KernelParams p) {
  unsigned int element = blockIdx.x * blockDim.x + threadIdx.x;
  if (element < unsigned(p.output_count())) {
    int i = int(element);
    int axis = p.attribute(kernal_attr::reduction::kAxis);
    int inner = axis < 0 ? 1 : p.input_stride(KernelInput::A, axis);
    int length =
        axis < 0 ? p.output_count() : p.input_shape(KernelInput::A, axis);
    int target = axis < 0 ? 0 : (i / (length * inner)) * inner + i % inner;
    float value = READ_C(target);
    int kind = p.attribute(kernal_attr::reduction::kGradientKind);
    if (kind == 1) {
      value = __fmul_rn(value, __fdiv_rn(1.0f, float(length)));
    }
    if (kind == 2 || kind == 3) {
      float extremum = READ_B(target);
      int base =
          axis < 0 ? 0 : (target / inner) * length * inner + target % inner;
      int matches = 0;
      for (int j = 0; j < length; ++j) {
        if (READ_A(base + j * inner) == extremum) {
          ++matches;
        }
      }
      value = (value / float(matches)) * float(READ_A(i) == extremum);
    }
    if (kind == 5 || kind == 6) {
      const float extremum = READ_B(target);
      const int base =
          axis < 0 ? 0 : (target / inner) * length * inner + target % inner;
      int selected = -1;
      for (int j = 0; j < length; ++j) {
        const int index = base + j * inner;
        const float candidate = READ_A(index);
        if (candidate == extremum || (candidate != candidate && extremum != extremum)) {
          selected = index;
          break;
        }
      }
      value = i == selected ? value : 0.0f;
    }
    WRITE_OUTPUT(i, value);
  }
}
// One independent scan per reduction row. The exclusive products never
// divide by zero or use a rounded, low precision forward result.
static __global__ void product_gradient(uint32_t* out, const uint32_t* a, const uint32_t* c,
                             KernelParams p, int rows, int length, int inner) {
  const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (row < rows) {
    const int base = (row / inner) * length * inner + row % inner;
    product_math::gradient(reinterpret_cast<float*>(out), READ_C(row), base, length, inner, [&](int index) {
      return READ_A(index);
    });
  }
}

void launch_reduce_grad_cuda(uint32_t* out, const uint32_t* a,
                             const uint32_t* b, const uint32_t* c,
                             const KernelParams& p) {
  if (p.output_count() > 0 && p.attribute(kernal_attr::reduction::kGradientKind) == 4) {
    const int axis = p.attribute(kernal_attr::reduction::kAxis);
    const int length = axis < 0 ? p.output_count() : p.input_shape(KernelInput::A, axis);
    const int inner = axis < 0 ? 1 : p.input_stride(KernelInput::A, axis);
    const int rows = p.output_count() / length;
    product_gradient<<<(unsigned(rows) + 255u) / 256u, 256, 0, current_cuda_stream()>>>(out, a, c, p, rows, length, inner);
    return;
  }
  if (p.output_count() > 0) {
    kernel_reduce_grad_cuda<<<(unsigned(p.output_count()) + 255u) / 256u,
                              256, 0, current_cuda_stream()>>>(out, a, b, c, p);
  }
}
}  // namespace elman
