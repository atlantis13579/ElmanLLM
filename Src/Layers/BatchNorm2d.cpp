#include "Layers/BatchNorm2d.h"
#include "Core/Graph.h"
#include "Core/TensorDispatch.h"

#include <cmath>
#include <stdexcept>

namespace elman::nn {

BatchNorm2d::BatchNorm2d(int channels, Backend backend, double epsilon, double momentum)
    : channels_(channels), epsilon_(epsilon), momentum_(momentum) {
  if (channels <= 0 || !std::isfinite(epsilon) || epsilon <= 0 ||
      !std::isfinite(momentum) || momentum <= 0 || momentum > 1)
    throw std::invalid_argument("Invalid BatchNorm2d configuration");
  weight_ = register_parameter("weight", Tensor::ones({channels}, backend, true));
  bias_ = register_parameter("bias", Tensor::zeros({channels}, backend, true));
  running_mean_ = register_buffer("running_mean", Tensor::zeros({channels}, backend));
  running_var_ = register_buffer("running_var", Tensor::ones({channels}, backend));
}

Tensor BatchNorm2d::forward(const Tensor& input, uint32_t) {
  if (input.shape().size() != 4 || input.shape()[1] != channels_) {
    throw std::invalid_argument("BatchNorm2d expects NCHW input");
  }
  if (!training()) {
    const Shape affine{1, channels_, 1, 1};
    const DType original_dtype = input.dtype();
    const Tensor input_fp32 = original_dtype == DType::Float32 ? input : cast(input, DType::Float32);
    Tensor center = reshape(running_mean_, affine);
    Tensor scale = reshape(rsqrt(add(running_var_, epsilon_)), affine);
    Tensor normalized = add(mul(mul(sub(input_fp32, center), scale), reshape(weight_, affine)),
                            reshape(bias_, affine));
    if (original_dtype != DType::Float32) {
      return cast(normalized, original_dtype);
    }
    return normalized;
  }
  Tensor result = batch_norm(input, weight_, bias_, epsilon_);
  graph::RecordingGuard no_grad;
  Tensor rows = reshape(permute(cast(input.detach(), DType::Float32), {1, 0, 2, 3}), {channels_, -1});
  const int count = rows.shape()[1];
  if (count < 2) {
    throw std::invalid_argument("BatchNorm2d needs at least two values per channel");
  }
  Tensor average = mean(rows, 1);
  Tensor centered = sub(rows, unsqueeze(average, 1));
  Tensor variance = mean(mul(centered, centered), 1);
  // Keep statistics on the device. Running variance uses Bessel's correction.
  const Tensor next_mean = add(mul(running_mean_, 1 - momentum_), mul(average, momentum_));
  const Tensor next_var = add(mul(running_var_, 1 - momentum_),
                              mul(variance, momentum_ * count / (count - 1)));
  // Guard running buffers atomically across all channels against non-finite batches without host sync.
  const Tensor zero_scalar = Tensor::zeros({}, average.backend(), false, DType::Float32);
  const Tensor batch_finite = eq(sum_all(add(mul(average, 0.0f), mul(variance, 0.0f))), zero_scalar);
  const Tensor safe_mean = where(batch_finite, next_mean, running_mean_);
  const Tensor safe_var = where(batch_finite, next_var, running_var_);
  dispatch_tensor_into("copy", running_mean_, {safe_mean});
  dispatch_tensor_into("copy", running_var_, {safe_var});
  ++running_mean_.node()->value->version;
  ++running_var_.node()->value->version;
  return result;
}

}  // namespace elman::nn
