#include "kernel.h"
#include "Kernals/dropout_math.h"
#include "Kernals/float64_random_math.h"

namespace elman {
void launch_dropout_cpu(uint32_t* out, const uint32_t* a, const uint32_t* b,
                        const uint32_t* c, const KernelParams& p) {
  for (int i = 0; i < p.output_count(); ++i) {
    const double probability = float64_random_parameter(p, 0);
    if (!p.attribute(kernal_attr::dropout::kTraining) || probability == 0.) {
      COPY_TYPED_ELEMENT(out, a, i, i, p.output_dtype());
      continue;
    }
    // Preserve the dense stream where its 32-bit counter is unique.
    const uint64_t position = dropout_position(i, p);
    const double sample = position <= UINT32_MAX ?
        double(elman_random(int(position), p.attribute(0), p.attribute(1))) :
        float64_random_unit(position, p.attribute(0), p.attribute(1));
    const bool keep = probability < 1. && sample >= probability;
    const float scale = floating_dropout_scale(DType(p.output_dtype()), probability, p.attribute(kernal_attr::dropout::kBackward) != 0);
    const bool masked = !keep && attention_dropout_backward(p);
    WRITE_OUTPUT(i, masked ? 0.f : READ_A(i) * (keep ? scale : 0.f));
  }
}
}  // namespace elman
