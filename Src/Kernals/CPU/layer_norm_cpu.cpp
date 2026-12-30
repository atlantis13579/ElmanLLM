#include "kernel.h"
#include "Backends/CpuParallel.h"

namespace elman {
void launch_layer_norm_cpu(uint32_t* out, const uint32_t* a, const uint32_t* b,
                           const uint32_t* c, const KernelParams& p) {
  if (p.output_count() <= 0) {
    return;
  }
  int length = 1;
  const int rank = p.input_rank(KernelInput::A);
  for (int axis = rank - p.attribute(kernal_attr::normalization::kTrailingDimensions);
       axis < rank; ++axis) {
    length *= p.input_shape(KernelInput::A, axis);
  }
  const int rows = p.output_count() / length;
  const float epsilon = float_attribute(p, kernal_attr::normalization::kEpsilon);
  const bool has_weight = p.input_rank(KernelInput::B) >= 0;
  const bool has_bias = p.input_rank(KernelInput::C) >= 0;
  parallel_for_cpu(rows, std::max(1, 4096 / std::max(1, length)), [&](int64_t begin, int64_t end) {
    for (int64_t row = begin; row < end; ++row) {
      const int base = int(row) * length;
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
      const float denom = EL_SQRT(variance + epsilon);
      for (int j = 0; j < length; ++j) {
        const int i = base + j;
        float value = (READ_A(i) - average) / denom;
        if (has_weight) {
          value *= READ_B(j);
        }
        if (has_bias) {
          value += READ_C(j);
        }
        WRITE_OUTPUT(i, value);
      }
    }
  });
}
}  // namespace elman
