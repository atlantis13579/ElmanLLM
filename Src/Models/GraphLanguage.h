#pragma once

#include "Core/Tensor.h"
#include "IO/Json.h"

namespace elman::language {

// The compiler emits a typed, ordered DAG, never a serialized model graph.
struct Node {
    std::string name, operation;
    Json attributes = Json::Object{};
    std::vector<std::string> inputs, outputs;
};
struct Port {
    std::string name, value;
    DType dtype = DType::Float32;
    Shape shape, max_shape;
};
struct Program {
    Json metadata = Json::Object{};
    std::vector<Port> inputs, outputs;
    std::vector<Node> nodes;
};

Program compile(const Json& source_bundle);
Json parse_catalog(const std::string& source);

} // namespace elman::language
