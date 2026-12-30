#include "Models/GraphModel.h"

#include <stdexcept>
#include "Core/Autocast.h"
#include "Core/Graph.h"

namespace elman {
namespace {
void validate_tensor(const language::Port& port, const Tensor& value, Backend backend) {
    if (!value.defined() || value.backend() != backend || value.dtype() != port.dtype)
        throw std::invalid_argument("Graph port dtype/backend mismatch: " + port.name);
    if (port.shape.size() != value.shape().size())
        throw std::invalid_argument("Graph port rank mismatch: " + port.name);
    for (size_t i = 0; i < port.shape.size(); ++i) {
        if (value.shape()[i] <= 0 || (port.shape[i] != -1 && port.shape[i] != value.shape()[i]))
            throw std::invalid_argument("Graph port shape mismatch: " + port.name);
        if (!port.max_shape.empty() && port.max_shape[i] > 0 && value.shape()[i] > port.max_shape[i])
            throw std::invalid_argument("Graph port exceeds maximum shape: " + port.name);
    }
}
} // namespace

GraphModel::GraphModel(const Json& definition, Backend backend, uint32_t seed)
    : GraphModel(language::compile(definition), backend, seed) {}

GraphModel::GraphModel(language::Program program, Backend backend, uint32_t seed)
    : Model(program.metadata.at("name").string(), program.metadata.at("architecture").string(), backend, seed),
      program_(std::move(program)) {
    task_ = program_.metadata.at("task").string();
    classes_ = program_.metadata.at("output_features").integer();
    const auto& input = program_.inputs.front();
    if (!input.shape.empty())
        sample_shape_.assign(input.shape.begin() + 1, input.shape.end());
    graph_ = std::make_unique<nn::GraphModule>(program_, backend, seed);
    for (const auto& parameter : graph_->named_parameters())
        parameters_.push_back({parameter.name, parameter.value});
}

nn::TensorMap GraphModel::forward(const nn::TensorMap& inputs, bool training, uint32_t seed) {
    if (inputs.size() != program_.inputs.size())
        throw std::invalid_argument("Graph input count mismatch");
    nn::TensorMap arguments;
    for (const auto& port : program_.inputs) {
        auto found = inputs.find(port.name);
        if (found == inputs.end())
            throw std::invalid_argument("Missing graph input: " + port.name);
        validate_tensor(port, found->second, backend_);
        arguments.emplace(port.value, found->second);
    }
    graph_->train(training);
    std::unique_ptr<graph::RecordingGuard> guard;
    if (!training)
        guard = std::make_unique<graph::RecordingGuard>();
    const auto values = graph_->run(arguments, seed);
    nn::TensorMap result;
    for (const language::Port& port : program_.outputs) {
        Tensor value = values.at(port.value);
        if (autocast::dtype() != DType::Float32 && value.dtype() == autocast::dtype() &&
            port.dtype == DType::Float32) {
            value = cast(value, DType::Float32);
        }
        validate_tensor(port, value, backend_);
        result.emplace(port.name, training ? value : value.detach());
    }
    return result;
}

Tensor GraphModel::forward(const Tensor& input, bool training, uint32_t seed) {
    if (program_.inputs.size() != 1 || program_.outputs.size() != 1)
        throw std::invalid_argument("Use named inputs for a multi-port graph");
    return forward(nn::TensorMap{{program_.inputs[0].name, input}}, training, seed).at(program_.outputs[0].name);
}

std::vector<Parameter> GraphModel::checkpoint_buffers() const {
    std::vector<Parameter> result;
    for (const auto& buffer : graph_->named_buffers(true))
        result.push_back({buffer.name, buffer.value});
    return result;
}
} // namespace elman
