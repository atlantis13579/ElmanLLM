#pragma once

#include "Core/tensor.h"

namespace elman::inference {

struct LayerNorm {
  Tensor weight, bias;
  double epsilon;
  Tensor operator()(const Tensor& value) const;
};

}  // namespace elman::inference
