#pragma once

#include <string_view>
#include "Core/tensor.h"

namespace elman {
inline std::string_view canonical_kernel(std::string_view name) {
  if (name == "index_select_backward") {
    return "index_select_grad";
  }
  return name;
}
namespace graph {
// Both graph executors must detect an untracked floating branch before a
// residual connection can hide it from the scalar-loss check.
void check_gradient_path(const std::vector<Tensor>& inputs, const Tensor& output);
}  // namespace graph
}  // namespace elman
