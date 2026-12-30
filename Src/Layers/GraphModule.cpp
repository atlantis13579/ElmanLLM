#include "Kernals/OperatorContracts.h"
#include "Layers/GraphModule.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

#include "Core/TensorDispatch.h"
#include "Core/RandomStream.h"
#include "Layers/Layers.h"
#include "Fusion/Fusion.h"

namespace elman::nn {
namespace {
Shape shape(const Json& values) {
  Shape result;
  for (const auto& value : values.array()) {
    result.push_back(value.integer());
  }
  return result;
}

class ParameterLayer final : public Module {
 public:
  ParameterLayer(const Json& config, Backend backend, uint32_t& seed) {
    const Shape dims = shape(config.at("shape"));
    shape_element_count(dims);
    const auto kind = config.string_or("initializer", "normal");
    Tensor value;
    if (kind == "normal") {
      value = Tensor::normal(dims, config.number_or("mean", 0),
                             config.number_or("stddev", 0.02), seed++, backend,
                             true);
    } else if (kind == "zeros" || kind == "ones") {
      value = kind == "zeros" ? Tensor::zeros(dims, backend, true)
                              : Tensor::ones(dims, backend, true);
    } else {
      throw std::invalid_argument("Unknown parameter initializer: " + kind);
    }
    weight_ = register_parameter("weight", value);
  }

 private:
  Tensor forward(const Tensor&, uint32_t) override {
    return weight_;
  }
  Tensor weight_;
};

class LayerNormalization final : public Module {
 public:
  LayerNormalization(const Json& config, Backend backend)
      : epsilon_(config.number_or("epsilon", 1e-5)) {
    const int width = config.at("features").integer();
    if (width <= 0 || epsilon_ <= 0) {
      throw std::invalid_argument("Invalid LayerNorm dimensions/epsilon");
    }
    weight_ =
        register_parameter("weight", Tensor::ones({width}, backend, true));
    bias_ = register_parameter("bias", Tensor::zeros({width}, backend, true));
  }

 private:
  Tensor forward(const Tensor& input, uint32_t) override {
    return layer_norm(input, weight_, bias_, epsilon_);
  }
  Tensor weight_, bias_;
  double epsilon_;
};

}  // namespace

std::unique_ptr<Module> create_layer(const std::string& type, const Json& c,
                                     Backend backend, uint32_t& seed) {
  if (type == "Linear" || type == "Conv2d") {
    const uint32_t layer_seed = seed;
    seed += 2;
    if (type == "Linear") {
      return std::make_unique<Linear>(c.at("in_features").integer(),
                                      c.at("out_features").integer(), backend,
                                      layer_seed, c.bool_or("bias", true));
    }
    return std::make_unique<Conv2d>(
        c.at("in_channels").integer(), c.at("out_channels").integer(),
        c.at("kernel_size").integer(), backend, layer_seed,
        c.int_or("stride", 1), c.int_or("padding", 0), c.bool_or("bias", true));
  }
  if (type == "GroupNorm") {
    return std::make_unique<GroupNorm>(c.at("groups").integer(),
                                       c.at("channels").integer(), backend,
                                       c.number_or("epsilon", 1e-5));
  }
  if (type == "BatchNorm2d") {
    return std::make_unique<BatchNorm2d>(c.at("channels").integer(), backend,
                                         c.number_or("epsilon", 1e-5),
                                         c.number_or("momentum", 0.1));
  }
  if (type == "LayerNorm") {
    return std::make_unique<LayerNormalization>(c, backend);
  }
  if (type == "Parameter") {
    return std::make_unique<ParameterLayer>(c, backend, seed);
  }
  if (type == "ReLU") {
    return std::make_unique<ReLU>();
  }
  if (type == "Dropout") {
    return std::make_unique<Dropout>(c.number_or("probability", 0.5));
  }
  return nullptr;
}

GraphModule::GraphModule(const language::Program& program, Backend backend,
                         uint32_t& seed)
    : backend_(backend) {
  for (const language::Port& port : program.inputs) {
    inputs_.push_back(port.value);
  }
  for (const language::Port& port : program.outputs) {
    outputs_.push_back(port.value);
  }
  for (const language::Node& operation : program.nodes) {
    Node node;
    node.name = operation.name;
    node.type = operation.operation;
    node.config = operation.attributes;
    node.inputs = operation.inputs;
    node.outputs = operation.outputs;
    if (node.type != "__contract") {
      validate_operation(node.type, node.config, node.inputs.size(), node.outputs.size());
    }
    if (std::unique_ptr<Module> module = create_layer(node.type, node.config, backend, seed)) {
      node.module = &register_module(node.name, std::move(module));
    } else if (node.type != "__contract") {
      node.executor = resolve_operation(node.type);
    }
    nodes_.push_back(std::move(node));
  }
  for (const Node& node : nodes_) {
    for (const std::string& input : node.inputs) {
      ++readers_[input];
    }
  }
  for (const std::string& output : outputs_) {
    ++readers_[output];
  }
}

TensorMap GraphModule::run(const TensorMap& inputs, uint32_t seed) {
  fusion::Scope fusion_scope;
  if (inputs.size() != inputs_.size()) {
    throw std::invalid_argument("Graph input count mismatch");
  }
  TensorMap values;
  uint32_t ordinal = 0;
  auto readers = readers_;
  for (const auto& name : inputs_) {
    values.emplace(name, inputs.at(name));
  }
  for (auto& node : nodes_) {
    std::vector<Tensor> operands;
    for (const auto& name : node.inputs) {
      operands.push_back(values.at(name));
    }
    std::vector<Tensor> result;
    try {
      if (node.type == "__contract") {
        const auto& value = operands.at(0);
        const auto expected = shape(node.config.at("shape"));
        const auto maximum = shape(node.config.at("max_shape"));
        bool valid = value.dtype() == parse_dtype(node.config.at("dtype").string()) &&
                     value.shape().size() == expected.size();
        for (size_t i = 0; valid && i < expected.size(); ++i)
          valid = (expected[i] == -1 || expected[i] == value.shape()[i]) &&
                  (maximum.empty() || maximum[i] == -1 || value.shape()[i] <= maximum[i]);
        if (!valid) throw std::invalid_argument(node.config.at("location").string() + ": function Tensor contract mismatch");
      } else if (node.module) {
        result.push_back(
            (*node.module)(operands.empty() ? Tensor{} : operands[0], operation_seed(seed, ordinal++)));
      } else {
        result = node.executor(operands, node.config, backend_,
                               operation_seed(seed, ordinal++), training());
      }
      if (training() && node.type != "causal_mask") {
        for (const Tensor& output : result) {
          graph::check_gradient_path(operands, output);
        }
      }
    } catch (const std::exception& error) {
      throw std::runtime_error("Layer " + node.name + " (" + node.type +
                               "): " + error.what());
    }
    if (result.size() != node.outputs.size()) {
      throw std::invalid_argument("Graph output count mismatch: " + node.name);
    }
    for (size_t i = 0; i < result.size(); ++i) {
      values.emplace(node.outputs[i], result[i]);
    }
    for (const auto& input : node.inputs) {
      if (--readers.at(input) == 0) {
        values.erase(input);
      }
    }
    for (const auto& output : node.outputs) {
      if (!readers[output]) {
        values.erase(output);
      }
    }
  }
  TensorMap result;
  for (const auto& name : outputs_) {
    result.emplace(name, values.at(name));
  }
  fusion_scope.finish();
  return result;
}

Tensor GraphModule::forward(const Tensor& input, uint32_t seed) {
  if (inputs_.size() != 1 || outputs_.size() != 1) {
    throw std::invalid_argument("Use run() for a multi-port graph");
  }
  return run({{inputs_[0], input}}, seed).at(outputs_[0]);
}
}  // namespace elman::nn
