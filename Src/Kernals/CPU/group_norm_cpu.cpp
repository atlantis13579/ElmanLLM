#include "kernel.h"
#include "Backends/CpuParallel.h"
#include "Kernals/group_norm_params.h"

namespace elman {
void launch_group_norm_cpu(uint32_t* out, const uint32_t* a, const uint32_t* b,
                           const uint32_t* c, const KernelParams& p) {
  if (p.output_count() <= 0) {
    return;
  }
  const int channels = p.input_shape(KernelInput::A, tensor_axis::image::kChannels);
  const int spatial = p.input_stride(KernelInput::A, tensor_axis::image::kChannels);
  const int per_group = channels / p.attribute(kernal_attr::group_norm::kGroups);
  const int length = per_group * spatial;
  const int total_groups = p.output_count() / length;
  const bool is_fp32 = p.input_dtype(KernelInput::A) == int(DType::Float32);
  const double eps64 = group_norm_epsilon(p);
  const float eps32 = float_attribute(p, kernal_attr::group_norm::kEpsilon);
  const bool has_weight = p.input_rank(KernelInput::B) >= 0;
  const bool has_bias = p.input_rank(KernelInput::C) >= 0;
  parallel_for_cpu(total_groups, std::max(1, 4096 / std::max(1, length)), [&](int64_t begin, int64_t end) {
    for (int64_t group = begin; group < end; ++group) {
      const int base = int(group) * length;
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
      if (is_fp32) {
        const float inverse = float(1.0 / std::sqrt(double(variance) + eps64));
        for (int j = 0; j < length; ++j) {
          const int i = base + j;
          const int channel = (i / spatial) % channels;
          const float scale = inverse * (has_weight ? READ_B(channel) : 1.0f);
          const float bias = (has_bias ? READ_C(channel) : 0.0f) - scale * average;
          WRITE_OUTPUT(i, scale * READ_A(i) + bias);
        }
      } else {
        const float denom = EL_SQRT(variance + eps32);
        for (int j = 0; j < length; ++j) {
          const int i = base + j;
          const int channel = (i / spatial) % channels;
          float value = (READ_A(i) - average) / denom;
          if (has_weight) {
            value *= READ_B(channel);
          }
          if (has_bias) {
            value += READ_C(channel);
          }
          WRITE_OUTPUT(i, value);
        }
      }
    }
  });
}
}  // namespace elman
