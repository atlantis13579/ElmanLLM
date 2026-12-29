#include "kernel.h"

namespace elman {
void launch_permute_cpu(uint32_t* out, const uint32_t* a, const uint32_t* b,
                        const uint32_t* c, const KernelParams& p) {
  if (!p.output_count()) {
    return;
  }
  const int last = p.output_rank() - 1;
  const int width = last < 0 ? 1 : p.output_shape(last);
  const int step = last < 0 ? 0 : p.input_stride(KernelInput::A, p.attribute(kernal_attr::permutation::kFirstAxis + last));
  // The innermost output row has a constant source stride. Decode the
  // remaining coordinates only once per row, including batched transposes.
  for (int row = 0; row < p.output_count() / width; ++row) {
    int flat = row, source = 0;
    for (int axis = last - 1; axis >= 0; --axis) {
      const int coordinate = flat % p.output_shape(axis);
      flat /= p.output_shape(axis);
      source += coordinate * p.input_stride(KernelInput::A, p.attribute(kernal_attr::permutation::kFirstAxis + axis));
    }
    for (int j = 0; j < width; ++j) {
      COPY_INPUT_A(row * width + j, source + j * step);
    }
  }
}
}  // namespace elman
