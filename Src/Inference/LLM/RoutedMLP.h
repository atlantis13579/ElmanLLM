#pragma once

#include "Inference/LLM/Experts.h"
#include "Inference/LLM/ProjectionWeight.h"

namespace elman::detail {
struct ExpertMLP {
    ProjectionWeight gate, up, down;
};
struct CudaExpertTable;

#ifdef ELMAN_HAS_CUDA
// Per-layer immutable weight descriptors. Only use with routes produced by
// route_experts on the same device. No per-request host routing data.
std::shared_ptr<const CudaExpertTable> prepare_experts(const std::vector<ExpertMLP>& experts,
                                                       DType dtype, int hidden, int intermediate);
Tensor routed_mlp(const CudaExpertTable& table, const Tensor& input, const ExpertRoutes& routes);
#endif
} // namespace elman::detail
