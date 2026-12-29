#include "kernel.h"

namespace elman {
void launch_scatter_cpu(uint32_t* out, const uint32_t* a, const uint32_t* b,
                        const uint32_t* c, const KernelParams& p) {
  if (out != a) {
    for (int i = 0; i < p.output_count(); ++i) {
      COPY_INPUT_A(i, i);
    }
  }
  // Apply updates in source order. Repeated destinations keep the last
  // value without scanning the entire source for every output element.
  const int axis = p.attribute(kernal_attr::indexing::kAxis);
  const int count = input_count(KernelInput::C, p);
  for (int j = 0; j < count; ++j) {
    const int selected = READ_INT_B(j);
    if (selected < 0 || selected >= p.output_shape(axis)) {
      continue;
    }
    int flat = j, target = 0;
    for (int d = p.output_rank() - 1; d >= 0; --d) {
      const int size = p.input_shape(KernelInput::C, d);
      const int coordinate = d == axis ? selected : flat % size;
      flat /= size;
      target += coordinate * p.input_stride(KernelInput::A, d);
    }
    if (p.input_dtype(KernelInput::C) == p.output_dtype()) {
      COPY_TYPED_ELEMENT(out, c, target, j, p.output_dtype());
    } else if (kernel_integer(p.output_dtype())) {
      WRITE_INT_OUTPUT(target, READ_INT_C(j));
    } else {
      WRITE_OUTPUT(target, READ_C(j));
    }
  }
}
}  // namespace elman
