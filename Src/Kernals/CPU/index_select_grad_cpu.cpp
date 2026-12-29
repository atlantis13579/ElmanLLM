#include "kernel.h"

namespace elman {
template <class T>
static void scatter_rows(T* output, const uint32_t* a, const uint32_t* b, const KernelParams& p) {
  if (!p.output_count()) {
    return;
  }
  std::fill_n(output, p.output_count(), T(0));
  const int axis = p.attribute(kernal_attr::indexing::kAxis);
  const int inner = output_stride(axis, p);
  const int length = p.output_shape(axis);
  const int outer = p.output_count() / (inner * length);
  const int count = input_count(KernelInput::B, p);
  for (int batch = 0; batch < outer; ++batch) {
    for (int j = 0; j < count; ++j) {
      const int id = READ_INT_B(j);
      if (unsigned(id) >= unsigned(length)) {
        continue;
      }
      T* target = output + (batch * length + id) * inner;
      const int base = (batch * count + j) * inner;
      for (int k = 0; k < inner; ++k) {
        if constexpr (sizeof(T) == sizeof(double)) {
          target[k] += reinterpret_cast<const double*>(a)[base + k];
        } else {
          target[k] += READ_A(base + k);
        }
      }
    }
  }
}

void launch_index_select_grad_cpu(uint32_t* out, const uint32_t* a,
                                  const uint32_t* b, const uint32_t*, const KernelParams& p) {
  if (p.output_dtype() == int(DType::Float64)) {
    scatter_rows(reinterpret_cast<double*>(out), a, b, p);
  } else {
    scatter_rows(reinterpret_cast<float*>(out), a, b, p);
  }
}
}  // namespace elman
