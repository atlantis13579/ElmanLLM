#pragma once

#include "Core/backend.h"
#include <functional>

namespace elman {
void submit_fusion_cuda(const std::vector<BufferPtr>& inputs, const std::vector<BufferPtr>& outputs,
                        const std::function<void()>& launch);
} // namespace elman
