#include "Backends/MPSGraph.h"

#include <stdexcept>

namespace elman::metal {
Tensor lower_translation_layer_norm(Graph m, const Operands& inputs, const KernelParams& p) {
  const int rank = p.input_rank(KernelInput::A);
  const int width = rank > 0 ? p.input_shape(KernelInput::A, rank - 1) : 0;
  if (rank < 1 || width < 128 || width > 8192 || width % 4 != 0 ||
      p.output_dtype() != int(DType::Float16) ||
      p.input_dtype(KernelInput::A) != int(DType::Float16) ||
      p.input_dtype(KernelInput::B) != int(DType::Float16) ||
      p.input_dtype(KernelInput::C) != int(DType::Float16) ||
      p.input_rank(KernelInput::B) != 1 || p.input_rank(KernelInput::C) != 1 ||
      p.input_shape(KernelInput::B, 0) != width ||
      p.input_shape(KernelInput::C, 0) != width ||
      p.output_count() % width != 0)
    throw std::invalid_argument("translation_layer_norm: invalid shape or dtype");

  Tensor input = m.float_work(inputs[0]);
  Tensor weight = m.float_work(inputs[1]);
  Tensor bias = m.float_work(inputs[2]);
  NSArray<NSNumber*>* axis = @[ @(rank - 1) ];
  Tensor centered = m.sub(input, m.mean(input, axis));
  Tensor variance = m.mean(m.square(centered), axis);
  Tensor normalized = m.mul(centered, m.rsqrt(m.add(variance, m.number(attribute_float(p, 0)))));
  return m.add(m.mul(normalized, weight), bias);
}
}  // namespace elman::metal
