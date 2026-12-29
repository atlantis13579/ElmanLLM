#include "kernel.h"

namespace elman {
void launch_gather_grad_cpu(uint32_t*, const uint32_t*, const uint32_t*, const uint32_t*, const KernelParams&);
void launch_gather_backward_cpu(uint32_t* out, const uint32_t* a, const uint32_t* b,
                                const uint32_t* c, const KernelParams& p) {
  launch_gather_grad_cpu(out, a, b, c, p);
}
}  // namespace elman
