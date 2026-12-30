#pragma once

#include "Models/GraphLanguage.h"
#include "Layers/Module.h"

namespace elman::nn {

using TensorMap = std::map<std::string, Tensor>;
using OperationExecutor = std::vector<Tensor> (*)(const std::vector<Tensor>& inputs,
                                                  const Json& config, Backend backend,
                                                  uint32_t seed, bool training);

// Executes the compiler DAG through native layers, autograd and fusion.
class GraphModule final : public Module {
 public:
  GraphModule(const language::Program& program, Backend backend, uint32_t& seed);
  TensorMap run(const TensorMap& inputs, uint32_t seed = 1);

 private:
  Tensor forward(const Tensor& input, uint32_t seed) override;
  struct Node {
    std::string name, type;
    Json config;
    std::vector<std::string> inputs, outputs;
    Module* module = nullptr;
    OperationExecutor executor = nullptr;
  };
  std::vector<std::string> inputs_, outputs_;
  std::vector<Node> nodes_;
  std::map<std::string, size_t> readers_;
  Backend backend_;
};

std::unique_ptr<Module> create_layer(const std::string& type,
                                     const Json& config, Backend backend,
                                     uint32_t& seed);
const Json& kernal_catalog();
void validate_operation(const std::string& type, const Json& config,
                        size_t inputs, size_t outputs);
OperationExecutor resolve_operation(const std::string& type);
std::vector<Tensor> execute_operation(const std::string& type,
                                      const std::vector<Tensor>& inputs,
                                      const Json& config, Backend backend,
                                      uint32_t seed, bool training);

}  // namespace elman::nn
