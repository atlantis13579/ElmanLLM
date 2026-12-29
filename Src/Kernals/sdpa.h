#pragma once
#include "Core/backend.h"
namespace elman {
class Tensor;
// Inference and explicit backward paths only. Fully blocked rows return zeros.
Tensor masked_softmax(const Tensor& logits);
namespace autograd {
Tensor softmax_gradient(const Tensor& probabilities, const Tensor& upstream, int axis);
}
// Private stages of the standard SDPA kernal, not graph rewrite rules.
void validate_sdpa_stage(bool backward, const BufferPtr& output,
                         const std::vector<BufferPtr>& inputs, const KernelParams& params);
namespace sdpa_attr {
constexpr int scale = 0, causal = 1, seed = 2, threshold = 3, dropout_scale = 4;
constexpr int query_offset = 5, weights_only = 6;
}
}
