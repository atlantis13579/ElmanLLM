#include "kernel.h"
#include "Kernals/expert_math.h"

namespace elman {
void launch_log_sigmoid_cpu(uint32_t* out, const uint32_t* a, const uint32_t*,
                            const uint32_t*, const KernelParams& p) {
    for (int i = 0; i < p.output_count(); ++i) {
        WRITE_OUTPUT(i, expert_log_sigmoid(READ_A(i)));
    }
}

void launch_expert_pair_cpu(uint32_t* out, const uint32_t* a, const uint32_t* b,
                            const uint32_t*, const KernelParams& p) {
    const int count = p.output_count() / 2, width = p.input_shape(KernelInput::A, 2);
    const bool raw = p.input_rank(KernelInput::B) < 0 || READ_INT_B(0) != 0;
    float* result = reinterpret_cast<float*>(out);
    for (int i = 0; i < count; ++i) {
        expert_pair(reinterpret_cast<const float*>(a) + i * width, width, raw, p.attribute(0) != 0,
                    result[i], result[i + count]);
    }
}
} // namespace elman
