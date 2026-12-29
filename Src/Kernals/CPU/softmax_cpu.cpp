#include "kernel.h"
#include "Backends/CpuMath.h"
#include "Backends/CpuParallel.h"
#include "Core/AllocationPool.h"
#include "Kernals/low_precision_softmax.h"
#include <vector>

namespace elman {
// The upstream derivative already includes dropout. A masked key can
// have an infinite upstream dot product even when all inputs are finite.
void launch_sdpa_gradient_cpu(uint32_t* out, const uint32_t* a, const uint32_t* b,
                              const uint32_t*, const KernelParams& p) {
  const int width = p.output_shape(p.output_rank() - 1);
  const float* weights = reinterpret_cast<const float*>(a);
  const float* upstream = reinterpret_cast<const float*>(b);
  float* result = reinterpret_cast<float*>(out);
  parallel_for_cpu(p.output_count() / width, 128, [&](int64_t begin, int64_t end) {
    for (int row = int(begin); row < end; ++row) {
      const int start = row * width, stop = start + width;
      double dot = 0;
      for (int i = start; i < stop; ++i) {
        if (weights[i] != 0) {
          dot += double(weights[i]) * upstream[i];
        }
      }
      const float mean = float(dot);
      for (int i = start; i < stop; ++i) {
        result[i] = weights[i] == 0 ? 0.f : weights[i] * (upstream[i] - mean);
      }
    }
  });
}

void launch_softmax_cpu(uint32_t* out, const uint32_t* a, const uint32_t* b,
                        const uint32_t* c, const KernelParams& p) {
  const int axis = p.attribute(kernal_attr::softmax::kAxis);
  const int inner = p.input_rank(KernelInput::A) == 0
                        ? 1
                        : p.input_stride(KernelInput::A, axis);
  const int length = p.input_rank(KernelInput::A) == 0
                         ? 1
                         : p.input_shape(KernelInput::A, axis);
  if (p.output_count() == 0) {
    return;
  }
  if (p.output_dtype() == int(DType::Float32) && p.input_dtype(KernelInput::A) == int(DType::Float32)) {
    if (inner == 1 && try_softmax_math_cpu(reinterpret_cast<float*>(out), reinterpret_cast<const float*>(a), p.output_count() / length, length)) return;
    // Reuse the FP32 reference-order implementation when vector libraries are
    // unavailable or the reduction has an inner stride. Its scalar exponential
    // adaptation and lane reduction retain the Float32 rounding order.
    KernelParams exact = p;
    exact.v[KernelParams::kAttributeSlot + 1] = 1;
    launch_low_precision_softmax_cpu(LowPrecisionSoftmax::Softmax, out, a, nullptr, exact);
    return;
  }
  if (inner == 1 && is_narrow_float(DType(p.input_dtype(KernelInput::A))) && cpu_vector_math_available()) {
    BufferPtr workspace = backend_workspace(Backend::CPU, checked_memory_mul(size_t(p.output_count()), 2 * sizeof(float)));
    float* input = static_cast<float*>(workspace->raw_pointer()), *output = input + p.output_count();
    for (int i = 0; i < p.output_count(); ++i) input[i] = READ_A(i);
    if (try_softmax_math_cpu(output, input, p.output_count() / length, length, true)) {
      for (int i = 0; i < p.output_count(); ++i) WRITE_OUTPUT(i, output[i]);
      return;
    }
  }
  for (int group = 0; group < p.output_count() / length; ++group) {
    const int base = (group / inner) * length * inner + group % inner;
    float maximum_value = -EL_INF;
    for (int j = 0; j < length; ++j) {
      maximum_value = EL_MAX(maximum_value, READ_A(base + j * inner));
    }
    // Long rows lose small exponential terms with serial Float32 accumulation.
    // The scalar fallback keeps them until the final normalization rounding.
    double denominator = 0.0;
    for (int j = 0; j < length; ++j) {
      denominator += EL_EXP(READ_A(base + j * inner) - maximum_value);
    }
    for (int j = 0; j < length; ++j) {
      const int i = base + j * inner;
      WRITE_OUTPUT(i, float(double(EL_EXP(READ_A(i) - maximum_value)) / denominator));
    }
  }
}

// Unscaled, unmasked rows. Reuse the optimized softmax and inspect only
// the first output unless a row may have been completely blocked.
void launch_sdpa_weights_cpu(uint32_t* out, const uint32_t* a, const uint32_t*,
                             const uint32_t*, const KernelParams& p) {
  const int axis = p.output_rank() - 1;
  const int width = p.output_shape(axis);
  KernelParams params = p;
  params.v[KernelParams::kAttributeSlot + kernal_attr::softmax::kAxis] = axis;
  launch_softmax_cpu(out, a, nullptr, nullptr, params);
  float* values = reinterpret_cast<float*>(out);
  const float* logits = reinterpret_cast<const float*>(a);
  for (int i = 0; i < p.output_count(); i += width) {
    if (std::isnan(values[i]) && std::all_of(logits + i, logits + i + width,
        [](float x) { return x == -std::numeric_limits<float>::infinity(); })) {
      std::fill_n(values + i, width, 0.f);
    }
  }
}
}  // namespace elman
