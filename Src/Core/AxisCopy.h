#pragma once

#include "Core/tensor.h"

namespace elman::detail {
// Source and destination must be disjoint. The caller owns the output graph.
void write_axis(const Tensor& destination, const Tensor& source, int axis, int offset);
}
