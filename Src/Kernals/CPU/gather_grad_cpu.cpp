#include "kernel.h"

namespace elman {
void launch_gather_grad_cpu(uint32_t* out, const uint32_t* a,
                            const uint32_t* b, const uint32_t*, const KernelParams& p) {
  const int axis = p.attribute(kernal_attr::indexing::kAxis);
  float* output = reinterpret_cast<float*>(out);
  std::fill_n(output, p.output_count(), 0.0f);
  const int count = input_count(KernelInput::A, p);
  for (int j = 0; j < count; ++j) {
    const int selected = READ_INT_B(j);
    if (unsigned(selected) >= unsigned(p.output_shape(axis))) {
      continue;
    }
    int flat = j;
    int target = 0;
    int stride = 1;
    for (int d = p.output_rank() - 1; d >= 0; --d) {
      const int coordinate = flat % p.input_shape(KernelInput::A, d);
      flat /= p.input_shape(KernelInput::A, d);
      target += (d == axis ? selected : coordinate) * stride;
      stride *= p.output_shape(d);
    }
    output[target] += READ_A(j);
  }
}
}  // namespace elman
