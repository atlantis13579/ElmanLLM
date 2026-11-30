#include "Models/GraphModel.h"
#include "Fusion/Fusion.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace elman;
namespace {
template <class T> std::string fingerprint(const std::vector<T>& values) {
    uint64_t hash = 14695981039346656037ull;
    const auto* bytes = reinterpret_cast<const uint8_t*>(values.data());
    for (size_t i = 0; i < values.size() * sizeof(T); ++i)
        hash = (hash ^ bytes[i]) * 1099511628211ull;
    std::ostringstream out;
    out << std::hex << std::setw(16) << std::setfill('0') << hash;
    return out.str();
}
Json strings(const std::vector<std::string>& values) {
    Json::Array result;
    for (const auto& value : values)
        result.emplace_back(value);
    return result;
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("Expected model.graph, backend and output report");
        const auto backend = parse_backend(argv[2]);
        if (!backend_available(backend))
            return 77;
        fusion::Policy no_fusion({false, true, {}});
        auto model = create_model(read_model_definition(argv[1]), backend, 1337);
        const auto& graph = dynamic_cast<GraphModel&>(*model);
        Json::Array nodes, parameters;
        for (const auto& node : graph.program().nodes)
            nodes.push_back(Json::Object{{"name", node.name},
                                         {"op", node.operation},
                                         {"attributes", node.attributes},
                                         {"inputs", strings(node.inputs)},
                                         {"outputs", strings(node.outputs)}});
        std::vector<int32_t> tokens(32), targets(32);
        for (size_t i = 0; i < tokens.size(); ++i) {
            tokens[i] = int(i * 7 % 65);
            targets[i] = int((i * 7 + 1) % 65);
        }
        const auto input = Tensor::from_int_data({2, 16}, tokens, backend);
        const auto evaluation = model->forward(input, false, 91).data();
        const auto logits = model->forward(input, true, 92);
        auto loss = cross_entropy(reshape(logits, {32, 65}), Tensor::from_int_data({32}, targets, backend));
        loss.backward();
        for (const auto& parameter : model->parameters()) {
            auto gradient = parameter.value.grad();
            if (gradient.size() != parameter.value.numel())
                throw std::runtime_error("Missing gradient");
            for (auto value : gradient)
                if (!std::isfinite(value))
                    throw std::runtime_error("Non-finite gradient");
            parameters.push_back(Json::Object{{"name", parameter.name},
                                              {"elements", double(parameter.value.numel())},
                                              {"initial", fingerprint(parameter.value.data())},
                                              {"gradient", fingerprint(gradient)}});
        }
        Json(Json::Object{{"backend", backend_name(backend)},
                          {"nodes", nodes},
                          {"parameters", parameters},
                          {"evaluation", fingerprint(evaluation)},
                          {"training", fingerprint(logits.data())},
                          {"loss", loss.data()[0]}})
            .write(argv[3]);
        std::cout << "Recorded " << parameters.size() << " parameters and gradients; loss=" << loss.data()[0] << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
