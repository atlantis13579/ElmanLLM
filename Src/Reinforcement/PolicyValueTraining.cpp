#include "Reinforcement/PolicyValueTraining.h"

#include <cmath>

#include "Core/Device.h"
#include "Reinforcement/Reinforcement.h"

namespace elman::policy {
namespace {
int validate_sample(const Model& model, const Sample& sample) {
  const int actions = validate_observation(model, sample.obs);
  if (sample.policy.size() != size_t(actions) ||
      !(std::abs(sample.value) <= 1)) {
    throw std::invalid_argument("Invalid policy/value target shape or value");
  }
  std::vector<bool> legal(actions);
  for (int a : sample.obs.legal) {
    legal[a] = true;
  }
  if (sample.action < 0 || sample.action >= actions || !legal[sample.action]) {
    throw std::invalid_argument("Sampled action must be legal");
  }
  double mass = 0;
  for (int i = 0; i < actions; ++i) {
    if (!std::isfinite(sample.policy[i]) || sample.policy[i] < 0 ||
        (!legal[i] && sample.policy[i] != 0)) {
      throw std::invalid_argument("Invalid target mass");
    }
    mass += sample.policy[i];
  }
  if (std::abs(mass - 1) > 1e-4) {
    throw std::invalid_argument("Target policy must sum to one");
  }
  return actions;
}
}  // namespace

UpdateResult train_batch(Model& model, Optimizer& opt,
                         const std::vector<Sample>& samples, int batch,
                         Objective objective, std::mt19937& random, bool preselected, GraphModel* loss_graph) {
  if (samples.empty() || batch < 1) {
    throw std::invalid_argument("A training batch needs samples");
  }
  if (preselected && samples.size() != size_t(batch))
    throw std::invalid_argument("A preselected batch needs exactly batch_size samples");
  const Shape& sample_shape = samples.front().obs.shape;
  const int actions = validate_sample(model, samples.front());
  for (size_t i = 1; i < samples.size(); ++i) {
    if (samples[i].obs.shape != sample_shape) {
      throw std::invalid_argument("Mixed shapes in training batch");
    }
    validate_sample(model, samples[i]);
  }
  std::uniform_int_distribution<size_t> draw(0, samples.size() - 1);
  const Backend backend = model.parameters().front().value.backend();
  DeviceScope owner(backend, model.parameters().front().value.device());
  Shape shape = sample_shape;
  shape.insert(shape.begin(), batch);
  std::vector<float> input;
  std::vector<float> policies;
  std::vector<float> values;
  std::vector<float> mask;
  std::vector<int32_t> chosen;
  for (int i = 0; i < batch; ++i) {
    const policy::Sample& s = samples[preselected ? size_t(i) : draw(random)];
    input.insert(input.end(), s.obs.data.begin(), s.obs.data.end());
    policies.insert(policies.end(), s.policy.begin(), s.policy.end());
    values.push_back(s.value);
    chosen.push_back(s.action);
    const size_t start = mask.size();
    mask.resize(start + actions, -1e30f);
    for (int a : s.obs.legal) {
      mask[start + a] = 0.0f;
    }
  }
  for (Parameter& p : model.parameters()) {
    p.value.zero_grad();
  }
  Tensor output = model.forward(Tensor::from_data(shape, input, backend), true);
  Tensor logits = slice(output, 1, 0, actions);
  Tensor prediction = squeeze(slice(output, 1, actions, actions + 1), 1);
  Tensor targets = Tensor::from_data({batch}, values, backend);
  if (loss_graph) {
    std::vector<float> weights(3, 0);
    weights.at(static_cast<size_t>(objective)) = 1;
    const nn::TensorMap losses = loss_graph->forward(nn::TensorMap{
        {"logits", logits},
        {"prediction", prediction},
        {"target_policy", Tensor::from_data({batch, actions}, policies, backend)},
        {"target_value", targets},
        {"actions", Tensor::from_int_data({batch}, chosen, backend)},
        {"legal_mask", Tensor::from_data({batch, actions}, mask, backend)},
        {"objective", Tensor::from_data({3}, weights, backend)}}, true);
    Tensor loss = losses.at("loss");
    const float total = loss.data().at(0);
    const float policy_val = losses.at("policy_loss").data().at(0);
    const float value_val = losses.at("value_loss").data().at(0);
    if (loss.numel() != 1 || !std::isfinite(total) || !std::isfinite(policy_val) || !std::isfinite(value_val)) {
      throw std::runtime_error("Non-finite source policy-value loss");
    }
    loss.backward();
    const double norm = opt.update(model, opt.learning_rate());
    return {opt.state().step, policy_val, value_val, norm};
  }
  Tensor cost = mse_loss(prediction, targets);
  Tensor masked = add(logits, Tensor::from_data({batch, actions}, mask, backend));
  Tensor policy;
  if (objective == Objective::Reinforce) {
    Tensor advantage = sub(targets, prediction.detach());
    policy = rl::policy_gradient_loss(
        masked, Tensor::from_int_data({batch}, chosen, backend), advantage);
  } else if (objective == Objective::Imitation) {
    policy =
        cross_entropy(masked, Tensor::from_int_data({batch}, chosen, backend));
  } else {
    policy = soft_target_cross_entropy(
        masked, Tensor::from_data({batch, actions}, policies, backend));
  }
  Tensor loss = add(policy, cost);
  if (!std::isfinite(loss.data().front())) {
    throw std::runtime_error("Non-finite policy-value loss");
  }
  loss.backward();
  double norm = opt.update(model, opt.learning_rate());
  return {opt.state().step, policy.data().front(), cost.data().front(), norm};
}
}  // namespace elman::policy
