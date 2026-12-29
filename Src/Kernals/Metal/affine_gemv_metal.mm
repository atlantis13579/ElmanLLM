#include "Backends/MPSGraph.h"

namespace elman::metal {
Tensor lower_affine_dequantize(Graph m, const Operands& inputs, const KernelParams& p);
Tensor lower_affine_gemv(Graph m, const Operands& inputs, const KernelParams& p) {
  Tensor matrix = lower_affine_dequantize(m, inputs, p);
  Tensor vector = m.reshape(inputs[3], @[ @(p.input_shape(KernelInput::A, 1)), @1 ]);
  Tensor rounded = m.cast(m.cast(matrix, inputs[3].dataType), MPSDataTypeFloat32);
  return m.reshape(m.matmul(rounded, m.cast(vector, MPSDataTypeFloat32)), shape(p));
}
}  // namespace elman::metal
