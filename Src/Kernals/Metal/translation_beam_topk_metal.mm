#include "Backends/MPSGraph.h"

#include <cmath>
#include <stdexcept>

namespace elman::metal {
Tensor lower_translation_beam_topk(Graph m, const Operands& inputs, const KernelParams& p) {
  const int count = p.attribute(0);
  if (p.input_rank(KernelInput::A) != 2 || p.output_rank() != 3 ||
      p.input_dtype(KernelInput::A) != int(DType::Float32) ||
      p.output_dtype() != int(DType::Float32) || count < 1 || count > 9 ||
      p.output_shape(1) != count || p.output_shape(2) != 2 ||
      p.input_shape(KernelInput::A, 0) != p.output_shape(0) ||
      p.input_shape(KernelInput::A, 1) < count)
    throw std::invalid_argument("translation_beam_topk: invalid dimensions or dtype");

  Tensor logits = inputs[0];
  const int batch = p.output_shape(0);
  Tensor maximum = m.max(logits, @[ @1 ]);
  Tensor shifted = m.sub(logits, maximum);
  Tensor normalizer = m.add(maximum, m.log(m.sum(m.exp(shifted), @[ @1 ])));
  Tensor positions = m.index(logits.shape, 1);
  Tensor work = logits;
  Tensor negative_infinity = m.number(-INFINITY);
  Tensor invalid_id = m.integer(p.input_shape(KernelInput::A, 1));
  NSMutableArray<MPSGraphTensor*>* chosen_scores = [NSMutableArray arrayWithCapacity:count];
  NSMutableArray<MPSGraphTensor*>* chosen_ids = [NSMutableArray arrayWithCapacity:count];
  for (int i = 0; i < count; ++i) {
    Tensor best = m.max(work, @[ @1 ]);
    Tensor id = m.min(m.select(m.equal(work, best), positions, invalid_id), @[ @1 ]);
    [chosen_scores addObject:m.sub(best, normalizer)];
    [chosen_ids addObject:m.cast(id, MPSDataTypeFloat32)];
    work = m.select(m.equal(positions, id), negative_infinity, work);
  }
  Tensor scores = count == 1 ? chosen_scores[0] : [m.g concatTensors:chosen_scores dimension:1 name:nil];
  Tensor ids = count == 1 ? chosen_ids[0] : [m.g concatTensors:chosen_ids dimension:1 name:nil];
  Shape lane_shape = @[ @(batch), @(count), @1 ];
  return [m.g concatTensors:@[ m.reshape(scores, lane_shape), m.reshape(ids, lane_shape) ]
                   dimension:2 name:nil];
}
}  // namespace elman::metal
