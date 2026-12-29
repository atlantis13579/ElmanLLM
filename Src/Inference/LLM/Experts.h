#pragma once

#include "Core/tensor.h"
#include <functional>

namespace elman {
enum class ExpertScore { Softmax, Sigmoid };
enum class ExpertGroupScore { Maximum, TopTwo };

struct ExpertRoutingOptions {
    int experts = 0, top_k = 0, groups = 1, selected_groups = 1;
    ExpertScore score = ExpertScore::Softmax;
    ExpertGroupScore group_score = ExpertGroupScore::Maximum;
    bool normalize = false;
    bool scale_normalized = true;
    bool zero_masked_groups = false; // Legacy source compatibility. Excluded groups are always ineligible.
    float scale = 1;
    float normalization_epsilon = 1e-20f;
    void validate() const;
};

struct ExpertRoutes {
    Tensor indices; // Int32 [tokens, top_k], stable lower-index tie breaking.
    Tensor weights; // Float32 [tokens, top_k], before the expert output cast.
    int experts = 0;
};

// Routing scores, group selection and weights execute on the operand backend.
// Correction bias affects selection only, never the returned mixture weights.
// If every selected logit is -infinity, the mixture weights are all zero.
ExpertRoutes route_experts(const Tensor& logits, const ExpertRoutingOptions& options,
                          const Tensor& correction_bias = {});

// Sparse inference: invoke only experts receiving tokens. Host metadata contains
// only IDs and a single pair of row permutations for arbitrary callbacks.
// The callback returns [selected_tokens, hidden] on the input backend/dtype.
Tensor evaluate_experts(const Tensor& input, const ExpertRoutes& routes,
                        const std::function<Tensor(int, const Tensor&)>& expert);
} // namespace elman
