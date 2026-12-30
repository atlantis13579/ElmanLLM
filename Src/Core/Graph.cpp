#include "Core/Graph.h"
#include "Core/LowPrecisionFloat.h"
#include "Kernals/OperatorContracts.h"

#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace elman {
namespace {

thread_local bool recording = true;

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

}  // namespace

namespace graph {

RecordingGuard::RecordingGuard() : previous_(recording) {
  recording = false;
}

RecordingGuard::~RecordingGuard() {
  recording = previous_;
}

Tensor tracked(Tensor output, const std::vector<Tensor>& parents,
               std::function<void(const Tensor&)> backward) {
  if (!recording) {
    return output;
  }
  bool needed = false;
  for (const Tensor& parent : parents) {
    needed |= parent.requires_grad();
  }
  if (!needed) {
    return output;
  }
  output.node()->requires_grad = true;
  output.node()->backward = std::move(backward);
  output.node()->saved_version = output.node()->value->version;
  for (const Tensor& parent : parents) {
    if (parent.defined()) {
      output.node()->parents.push_back(parent.node());
      output.node()->versions.push_back(parent.node()->value->version);
    }
  }
  return output;
}

void check_gradient_path(const std::vector<Tensor>& inputs, const Tensor& output) {
  if (!recording || !output.defined() || output.requires_grad() ||
      !(is_differentiable_float(output.dtype()) || is_complex(output.dtype()))) {
    return;
  }
  for (const Tensor& input : inputs) {
    if (input.requires_grad()) {
      throw std::invalid_argument("Differentiable graph operation is missing its backward implementation");
    }
  }
}

static std::vector<std::shared_ptr<TensorNode>> traverse(const Tensor& output, bool validate) {
  struct Frame {
    std::shared_ptr<TensorNode> node;
    size_t next = 0;
  };
  std::vector<std::shared_ptr<TensorNode>> topology;
  std::unordered_set<TensorNode*> seen;
  std::vector<Frame> stack{{output.node()}};
  seen.insert(output.node().get());
  while (!stack.empty()) {
    Frame& frame = stack.back();
    const std::shared_ptr<TensorNode>& node = frame.node;
    if (validate && !frame.next) {
      require(!node->backward || node->saved_version == node->value->version,
              "A graph output was modified before backward");
    }
    if (frame.next == node->parents.size()) {
      topology.push_back(node);
      stack.pop_back();
      continue;
    }
    const size_t i = frame.next++;
    const std::shared_ptr<TensorNode>& parent = node->parents[i];
    if (validate) {
      require(node->versions[i] == parent->value->version,
              "A graph input was modified before backward");
    }
    if (seen.insert(parent.get()).second) {
      stack.push_back({parent});
    }
  }
  return topology;
}

std::vector<std::shared_ptr<TensorNode>> topological_order(const Tensor& output) {
  require(output.defined(), "Undefined tensor");
  return traverse(output, true);
}

}  // namespace graph

std::string Tensor::graph_json() const {
  require(defined(), "Undefined tensor");
  std::unordered_map<TensorNode*, size_t> ids;
  const std::vector<std::shared_ptr<TensorNode>> nodes = graph::traverse(*this, false);
  for (size_t i = 0; i < nodes.size(); ++i) {
    ids[nodes[i].get()] = i;
  }

  std::ostringstream stream;
  stream << "{\"format\":\"elman.graph.trace\",\"version\":1,\"nodes\":[";
  for (size_t i = 0; i < nodes.size(); ++i) {
    const std::shared_ptr<TensorNode>& node = nodes[i];
    if (i) {
      stream << ',';
    }
    stream << "{\"id\":" << i << ",\"op\":\"" << node->operation
           << "\",\"shape\":[";
    for (size_t j = 0; j < node->shape.size(); ++j) {
      if (j) {
        stream << ',';
      }
      stream << node->shape[j];
    }
    stream << "],\"requires_grad\":" << (node->requires_grad ? "true" : "false")
           << ",\"inputs\":[";
    for (size_t j = 0; j < node->parents.size(); ++j) {
      if (j) {
        stream << ',';
      }
      stream << ids[node->parents[j].get()];
    }
    stream << "]}";
  }
  stream << "],\"output\":" << ids[node_.get()] << '}';
  return stream.str();
}

}  // namespace elman
