#include "Backends/MPSGraph.h"

namespace elman::metal {
Tensor lower_tanh(Graph m, const Operands& inputs, const KernelParams&) {
  Tensor a = m.float_work(inputs[0]);
  return [m.g tanhWithTensor:a name:nil];
}
}  // namespace elman::metal
