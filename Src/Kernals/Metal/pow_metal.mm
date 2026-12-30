#include "Backends/MPSGraph.h"

namespace elman::metal {
Tensor lower_pow(Graph m, const Operands& inputs, const KernelParams& p) {
  Tensor lhs = m.float_work(inputs[0]), rhs = m.float_work(inputs[1]);
  if (lhs.dataType != rhs.dataType) {
    MPSDataType type = is_compute_float(DType(p.input_dtype(KernelInput::A))) ||
                        is_compute_float(DType(p.input_dtype(KernelInput::B)))
                    ? MPSDataTypeFloat32
                    : storage_type(DType(p.output_dtype()));
    if (type == MPSDataTypeBool) {
      type = MPSDataTypeInt64;
    }
    lhs = m.cast(lhs, type);
    rhs = m.cast(rhs, type);
  }
  Tensor primary = [m.g powerWithPrimaryTensor:lhs secondaryTensor:rhs name:nil];
  if (lhs.dataType == MPSDataTypeFloat32 || lhs.dataType == MPSDataTypeFloat16 ||
      lhs.dataType == MPSDataTypeBFloat16) {
    Tensor zero = m.number(0.0, lhs.dataType);
    Tensor half_val = m.number(0.5, rhs.dataType);
    Tensor two_val = m.number(2.0, rhs.dataType);
    Tensor negative = m.less(lhs, zero);
    Tensor integer_exp = m.equal([m.g floorWithTensor:rhs name:nil], rhs);
    Tensor odd_exp = [m.g notEqualWithPrimaryTensor:m.mul([m.g floorWithTensor:m.mul(rhs, half_val) name:nil], two_val)
                                    secondaryTensor:rhs
                                               name:nil];
    Tensor abs_pow = [m.g powerWithPrimaryTensor:[m.g absoluteWithTensor:lhs name:nil]
                                 secondaryTensor:rhs
                                            name:nil];
    Tensor signed_pow = m.select(odd_exp, [m.g negativeWithTensor:abs_pow name:nil], abs_pow);
    return m.select(m.both(negative, integer_exp), signed_pow, primary);
  }
  return primary;
}
}  // namespace elman::metal
