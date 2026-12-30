#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "Core/Autocast.h"
#include "Fusion/Fusion.h"
#include "IO/checkpoint.h"
#include "Inference/InferenceSession.h"
#include "Models/GraphModel.h"
#include "Runtime/RunContext.h"

using namespace elman;
namespace {
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <class F> void rejects(F action, const std::string& diagnostic = "") {
    try {
        action();
    } catch (const std::exception& error) {
        if (!diagnostic.empty() && std::string(error.what()).find(diagnostic) == std::string::npos)
            throw std::runtime_error("Unexpected diagnostic: " + std::string(error.what()));
        return;
    }
    throw std::runtime_error("Invalid graph accepted");
}
void write(const std::filesystem::path& path, const std::string& source) {
    std::ofstream file(path);
    file << source;
    check(bool(file), "Cannot write fixture");
}
TrainingState state_for(const Model& model) {
    TrainingState state;
    state.optimizer = "adam";
    for (const auto& p : model.parameters()) {
        state.first_moment.emplace_back(p.value.numel(), 0.0f);
        state.second_moment.emplace_back(p.value.numel(), 0.0f);
    }
    return state;
}
void graph_tests(Backend backend, const std::filesystem::path& directory) {
    const std::string source = R"(
    model(name = "Branch");
    function add(a, b) { return a + b; }
    function main(x: Tensor([-1, 2], dtype = Float32), y: Tensor([-1, 2]))
        -> (prediction: Tensor([-1, 2]), indices: Tensor([-1, 2], dtype = Int32)) {
      dense = Linear(x, in_features = 2, out_features = 2);
      result = add(dense, y);
      sorted, indices = sort(result);
      return result, indices;
    }
  )";
    const auto path = directory / "branch.graph";
    write(path, source);
    const auto definition = read_model_definition(path);
    check(parse_model_definition("\xef\xbb\xbf" + source, "branch.graph").dump(0) == definition.dump(0),
          "BOM and Windows line endings preserve checkpoint contracts");
    auto model = create_model(definition, backend, 10);
    auto* graph = dynamic_cast<GraphModel*>(model.get());
    graph->parameters()[0].value.assign({1, 2, 3, 4});
    graph->parameters()[1].value.assign({0, 0});
    nn::TensorMap inputs{{"x", Tensor::from_data({1, 2}, {2, 1}, backend)},
                         {"y", Tensor::from_data({1, 2}, {1, 2}, backend)}};
    auto result = graph->forward(inputs, true);
    check(result.at("prediction").data() == std::vector<float>({5, 12}), "Branch values");
    sum_all(result.at("prediction")).backward();
    check(graph->parameters()[0].value.grad() == std::vector<float>({2, 1, 2, 1}), "Branch gradients");
    check(result.at("indices").int_data() == std::vector<int32_t>({0, 1}), "Tuple native results");
    check(!result.at("prediction").graph_json().empty(), "Autograd graph export");
    const auto checkpoint = directory / "branch.elman";
    save_checkpoint(checkpoint.string(), *model, definition, state_for(*model));
    auto session = load_model_session(path.string(), checkpoint.string(), backend, backend == Backend::CPU ? -1 : 0);
    auto actual = session.run(inputs);
    check(actual.at("prediction").data() == result.at("prediction").data(), "Named inference session");
    check(!actual.at("prediction").requires_grad(), "Inference disables autograd");
    rejects([&] { graph->forward(nn::TensorMap{{"x", inputs.at("x")}}, false); });
    rejects([&] { graph->forward(nn::TensorMap{{"x", inputs.at("x")}, {"z", inputs.at("y")}}, false); });
}
void invalid_tests() {
    const std::string prefix = "function main(x: Tensor([-1, 2])) -> Tensor([-1, 2]) { ";
    for (const auto& body : {"return missing;",
                             "y = missing(x); return y;",
                             "return add(x);",
                             "return add(x, x, typo = 1);",
                             "return mul_scalar(x, b = true);",
                             "return Linear(x, in_features = 1.5, out_features = 2);",
                             "return Linear(x, in_features = 2);",
                             "return x + 1",
                             "return x; x = x;",
                             "x = add(x, a = x); return x;",
                             "x = add(a = x, x); return x;",
                             "x = add(x, b = x, b = x); return x;",
                             "return 1 / 0;",
                             "x, x = sort(x); return x;",
                             "for i in range(10001) { x = x; } return x;",
                             "for i in range(2) { return x; } return x;",
                             "const int k = 2; return x;",
                             "const k : int = 2.5; return x;",
                             "const int(2) k = 2; return x;",
                             "const k : bool = 1; return x;",
                             "const k : float = 1; k = 2; return x;",
                             "const k = 1; for i in range(1) { k = 2; } return x;",
                             "for i in range(1) { i = 2; } return x;",
                             "assert(false); return x;",
                             "assert(1); return x;",
                             "assert(x); return x;",
                             "assert(x > 0); return x;",
                             "assert(4 % 0 == 0); return x;",
                             "assert(4.5 % 2 == 0); return x;",
                             "assert(true, 1); return x;",
                             "assert(true, \"msg\", 2); return x;",
                             "assert(condition = true); return x;",
                             "return elman.no_such_operator(x);"}) {
        rejects([&] { parse_model_definition(prefix + body + "}", "invalid.graph"); }, "invalid.graph:");
    }
    for (const auto& source :
         {"function main(x) { return x; }", "function main(x: Tensor([2])) -> (y: Tensor([2]) = 1) { return x; }",
          "function f(x) {} function main(x: Tensor([2])) -> Tensor([2]) { return x; }",
          "const int x = 1.2; function main(x: Tensor([2])) -> Tensor([2]) { return x; }", "const dropout = 0.1;",
          "model + 1;", "model;", "function main(x: Tensor([0])) -> Tensor([2]) { return x; }",
          "function main(x: Tensor([-1, 2], sample_shape = [3])) -> Tensor([-1, 2]) { return x; }",
          "function main(x: Tensor([-1, 2], max_shape = [1])) -> Tensor([-1, 2]) { return x; }",
          "function main(x: Tensor([-1, 2], max_shape = [])) -> Tensor([-1, 2]) { return x; }",
          "function main(x: Tensor([2], dtype = Nope)) -> Tensor([2]) { return x; }",
          "function main(x: Tensor([2], dtype = TF32)) -> Tensor([2]) { return x; }",
          "function f(x) { return f(x); } function main(x: Tensor([2])) -> Tensor([2]) { return f(x); }",
          "function f(x, k: int) { return x * k; } function main(x: Tensor([2])) -> Tensor([2]) { return f(x, 1.5); }",
          "function main(x: Tensor([2])) -> Tensor([2]) { return x; } function main(x) { return x; }",
          "function main(x: Tensor([2]), x: Tensor([2])) -> Tensor([2]) { return x; }"}) {
        rejects([&] { parse_model_definition(source, "invalid.graph"); });
    }
    rejects([] { create_model(Json::Object{{"format", "elman.model"}, {"version", 2}}, Backend::CPU); });
}
void function_tests(Backend backend, const std::filesystem::path& directory) {
    const auto definition = parse_model_definition(R"(
    const factor = 999;
    function scale(x, factor: float = 3) { return x * factor; }
    function main(x: Tensor([-1, 2])) -> Tensor([-1, 2]) {
      for i in range(2) {
        const count : int = 3;
        x = scale(scale(x), factor = count);
      }
      return x;
    }
  )");
    auto model = create_model(definition, backend);
    auto input = Tensor::from_data({1, 2}, {1, 2}, backend, true);
    auto output = model->forward(input, true);
    check(output.data() == std::vector<float>({81, 162}), "Scoped arguments and unrolled loops");
    sum_all(output).backward();
    check(input.grad() == std::vector<float>({81, 81}), "Function gradient");

    const auto imports = directory / "imports";
    std::filesystem::create_directories(imports);
    write(imports / "scale.graph", "function scale(x, factor: float = 2) { return x * factor; }");
    write(imports / "library.graph", "import \"scale.graph\";");
    const auto file = directory / "portable.graph";
    write(file, R"(import "imports/library.graph";
    function main(x: Tensor([2])) -> Tensor([2]) { return library.scale.scale(x); }
  )");
    const auto bundle = read_model_definition(file);
    write(imports / "scale.graph", "import \"library.graph\";");
    rejects([&] { read_model_definition(file); }, "Cyclic");
    check(create_model(bundle, backend)->forward(Tensor::ones({2}, backend), false).data() ==
              std::vector<float>({2, 2}),
          "Embedded source is independent of changed imports");
    write(imports / "scale.graph", "import \"missing.graph\";");
    rejects([&] { read_model_definition(file); });

    auto typed = create_model(parse_model_definition(R"(
    function f(x: Tensor([-1, 3])) -> Tensor([-1, 3]) { return x; }
    function main(x: Tensor([-1, 2])) -> Tensor([-1, 2]) { return f(x); }
  )"),
                              backend);
    rejects([&] { typed->forward(input, false); }, "contract mismatch");
    auto independent = create_model(parse_model_definition(R"(
    function dense(x) { return Linear(x, in_features = 2, out_features = 2); }
    function main(x: Tensor([-1, 2])) -> Tensor([-1, 2]) { return dense(x) + dense(x); }
  )"),
                                    backend);
    check(independent->parameters().size() == 4, "Each function invocation owns independent weights");

    auto shared = create_model(parse_model_definition(R"(
    function main(x: Tensor([-1, 2])) -> Tensor([-1, 2]) {
      weight = Parameter(shape = [2, 2], initializer = "ones");
      return linear(x, weight) + linear(x, weight);
    }
  )"),
                               backend);
    sum_all(shared->forward(Tensor::ones({1, 2}, backend), true)).backward();
    check(shared->parameters().size() == 1, "Tied parameter registered once");
    check(shared->parameters()[0].value.grad() == std::vector<float>(4, 2),
          "Tied parameter accumulates both gradients");
}
void declaration_tests(Backend backend) {
    const auto definition = parse_model_definition(R"(
        const mlp_ratio = 4;
        const dropout = 0.1;
        const explicit_ratio : int = 4;
        const explicit_dropout : float = 0.1;
        const flag = true;
        const label = "module";
        const dimensions = [-1, 2];
        assert(mlp_ratio == explicit_ratio);
        assert(dropout == explicit_dropout);
        assert(-0 == 0 and [0, [1.0, none]] == [-0.0, [1, none]]);
        assert(1 != true and "1" != 1);
        assert(mlp_ratio % 2 == 0 and mlp_ratio >= 4 and mlp_ratio <= 4);
        assert(1 + 2 * 3 == 7 and -2 * 4 < -3);
        assert(not false and flag and label != "other");
        assert(true or 1 / 0 > 1);
        assert(not (false and 1 % 0 == 0));
        function main(x : Tensor(dimensions, dtype = Float32)) -> Tensor(dimensions, dtype = Float32) {
            const local = 0.5;
            const typed : float = 0.5;
            assert(local == typed);
            for i in range(2) {
                const count = i + 1;
                assert(count > 0);
                x = x * count;
            }
            return x * explicit_ratio;
        }
    )");
    auto model = create_model(definition, backend);
    check(model->forward(Tensor::ones({1, 2}, backend), false).data() == std::vector<float>({8, 8}),
          "Inferred and explicit constants, compile-time expressions and assertions");
    rejects(
        [] {
            parse_model_definition(R"(
        const num_heads = 0;
        assert(num_heads > 0, "heads must be positive");
        function main(x : Tensor([2])) -> Tensor([2]) { return x; }
    )",
                                   "assertion.graph");
        },
        "assertion.graph:3:");
    rejects(
        [] {
            parse_model_definition(R"(
        function block(x, width : int, heads : int) {
            assert(heads > 0);
            assert(width % heads == 0, "width must divide heads");
            return x;
        }
        function main(x : Tensor([2])) -> Tensor([2]) { return block(x, width = 5, heads = 2); }
    )");
        },
        "width must divide heads");
}
void namespace_tests(Backend backend, const std::filesystem::path& directory) {
    const auto a = directory / "a.graph", b = directory / "b.graph", library = directory / "library.graph";
    write(a, R"(const dropout = 2;
        const epsilon = 0.1;
        function block(x, factor : float = dropout) { return x * factor + epsilon; })");
    write(b, R"(const dropout = 3;
        const epsilon = 0.2;
        function block(x, factor : float = dropout) { return x * factor + epsilon; })");
    write(library, R"(import "a.graph" as inner;
        function block(x) { return inner.block(x); })");
    const auto root = directory / "namespaces.graph";
    write(root, R"(import "a.graph" as first;
        import "b.graph" as second;
        import "library.graph";
        const epsilon = 99;
        const dropout = 100;
        assert(first.dropout == 2 and second.dropout == 3);
        function main(x : Tensor([2])) -> Tensor([2]) {
            return library.block(x) + second.block(x);
        })");
    const auto definition = read_model_definition(root);
    const auto output = create_model(definition, backend)->forward(Tensor::ones({2}, backend), false).data();
    for (auto value : output)
        check(std::abs(value - 5.3f) < 1e-6f, "Module defaults captured caller globals");
    for (
        const auto& source :
        {R"(import "a.graph"; function main(x : Tensor([2])) -> Tensor([2]) { return block(x); })",
         R"(import "a.graph"; function main(x : Tensor([2])) -> Tensor([2]) { return x * dropout; })",
         R"(import "a.graph" as alias; import "b.graph" as alias; function main(x : Tensor([2])) -> Tensor([2]) { return x; })",
         R"(import "a.graph" as elman; function main(x : Tensor([2])) -> Tensor([2]) { return x; })",
         R"(import "a.graph" as alias; const alias = 1; function main(x : Tensor([2])) -> Tensor([2]) { return x; })",
         R"(import "a.graph"; function main(x : Tensor([2])) -> Tensor([2]) { a = x; return x; })",
         R"(import "a.graph"; function main(a : Tensor([2])) -> Tensor([2]) { return a; })",
         R"(import "a.graph"; function main(x : Tensor([2])) -> Tensor([2]) { for a in range(1) { x = x; } return x; })",
         R"(import "a.graph"; function main(x : Tensor([2])) -> Tensor([2]) { return a.missing(x); })"}) {
        write(root, source);
        rejects([&] { read_model_definition(root); });
    }
    // A callee cannot capture a constant from the importing module.
    write(a, "function block(x) { return x * caller_only; }");
    write(root, R"(import "a.graph"; const caller_only = 7;
        function main(x : Tensor([2])) -> Tensor([2]) { return a.block(x); })");
    rejects([&] { read_model_definition(root); }, "Undefined name: caller_only");
}
void training_shape_tests(Backend backend) {
    auto model = create_model(parse_model_definition(R"(
        model(task = "language_modeling", output_features = 4);
        function main(x : Tensor([-1, -1], dtype = Int32, max_shape = [-1, 16])) -> Tensor([-1, -1, 4]) {
            w = Parameter(shape = [4, 4]);
            return embedding(x, w);
        })"),
                              backend);
    check(model->sample_shape() == Shape{-1}, "Training shape leaked into graph signature");
    for (int length : {3, 8}) {
        check(training_sample_shape(*model, Json::Object{{"sample_shape", Json::Array{length}}}) == Shape{length},
              "Training window must come from data configuration");
        const auto input = Tensor::from_int_data({1, length}, std::vector<int32_t>(length, 1), backend);
        check(model->forward(input, false).shape() == Shape({1, length, 4}),
              "Graph cannot infer multiple sequence lengths");
    }
    check(training_sample_shape(*model, Json::Object{{"sequence_length", 5}}) == Shape{5}, "Sequence length shorthand");
    check(sampling_context_length(*model, Json::Object{}) == 16, "Sampling must use execution bounds");
    check(sampling_context_length(*model, Json::Object{{"context_length", 7}}) == 7, "Independent sampling context");
    for (const auto& config :
         {Json::Object{}, Json::Object{{"sample_shape", Json::Array{17}}},
          Json::Object{{"sample_shape", Json::Array{-1}}}, Json::Object{{"sample_shape", Json::Array{1, 8}}},
          Json::Object{{"sample_shape", Json::Array{8}}, {"sequence_length", 4}}})
        rejects([&] { training_sample_shape(*model, config); });
    rejects([&] { sampling_context_length(*model, Json::Object{{"context_length", 17}}); });
}
void state_tests(Backend backend, const std::filesystem::path& directory) {
    const auto definition = parse_model_definition(R"(
    function main(x: Tensor([-1, 2, 2, 2])) -> Tensor([-1, 2, 2, 2]) {
      return BatchNorm2d(x, channels = 2);
    }
  )");
    auto model = create_model(definition, backend);
    auto input = Tensor::normal({2, 2, 2, 2}, 3, 1, 5, backend);
    const auto before = model->checkpoint_buffers()[0].value.data();
    sum_all(model->forward(input, true)).backward();
    check(before != model->checkpoint_buffers()[0].value.data(), "Training updates buffers");
    const auto evaluation = model->forward(input, false).data();
    const auto file = directory / "state.elman";
    save_checkpoint(file.string(), *model, definition, state_for(*model));
    auto restored = create_model(definition, backend, 900);
    load_checkpoint(file.string(), *restored, definition);
    check(evaluation == restored->forward(input, false).data(), "Checkpoint restores running buffers");
}
void catalog_tests() {
    check(nn::kernal_catalog().at("entries").object().size() > 100, "Native catalog coverage");
    nn::validate_operation("Linear", Json::Object{{"in_features", 2}, {"out_features", 3}}, 1, 1);
    rejects([] { nn::validate_operation("Linear", Json::Object{{"out_features", 3}}, 1, 1); });
    nn::validate_operation("linear", Json::Object{}, 2, 1);
    nn::validate_operation("linear", Json::Object{}, 3, 1);
    rejects([] { nn::validate_operation("linear", Json::Object{}, 4, 1); });
    nn::validate_operation("concat", Json::Object{{"dim", 0}}, 5, 1);
    rejects([] { nn::validate_operation("concat", Json::Object{{"dim", 0}}, 0, 1); });
    nn::validate_operation("split", Json::Object{{"size", 2}}, 1, 4);
    nn::validate_operation("sort", Json::Object{}, 1, 2);
    rejects([] { nn::validate_operation("sort", Json::Object{}, 1, 1); });
    rejects([] { nn::validate_operation("rms_norm", Json::Object{{"rounding", "typo"}}, 2, 1); });
}
void fusion_tests(Backend backend, const std::filesystem::path& directory) {
    auto model = create_model(parse_model_definition(R"(
    function main(x: Tensor([-1, 256]), y: Tensor([-1, 256])) -> Tensor([-1, 256]) {
      return elman.relu((x + y) * 2 - 1);
    }
  )"),
                              backend);
    auto* graph = dynamic_cast<GraphModel*>(model.get());
    auto x = Tensor::normal({4, 256}, 0, 1, 11, backend, true);
    auto y = Tensor::normal({4, 256}, 0, 1, 12, backend, true);
    std::vector<float> baseline;
    {
        fusion::Policy policy({false, true, directory / "fusion"});
        baseline = graph->forward({{"x", x}, {"y", y}}, false).at("output").data();
    }
    const auto before = fusion::statistics();
    {
        fusion::Policy policy({true, true, directory / "fusion"});
        const auto result = graph->forward({{"x", x}, {"y", y}}, true).at("output");
        const auto actual = result.data();
        for (size_t i = 0; i < actual.size(); ++i)
            check(std::abs(actual[i] - baseline[i]) < 1e-5f, "Fused parity");
        sum_all(result).backward();
        const auto gradient = x.grad();
        for (size_t i = 0; i < gradient.size(); ++i)
            check(gradient[i] == (baseline[i] > 0 ? 2 : 0), "Fused gradient parity");
    }
    const auto after = fusion::statistics();
    if (backend != Backend::CPU) {
        check(after.launches > before.launches, "Graph did not execute fused kernels");
        check(after.verified > before.verified, "Graph fusion was not verified");
        check(after.compile_failures == before.compile_failures, "Fusion compilation failure");
    }
}
void graph_regression_tests(Backend backend, const std::filesystem::path& directory) {
    // 1. PascalCase DType constants (BFloat16, Bool, etc.) and rdiv_scalar (scalar / tensor).
    const Json dtype_and_rdiv = parse_model_definition(R"(
        function main(x: Tensor([-1, 2], dtype = Float32)) -> (reciprocal: Tensor([-1, 2], dtype = Float32),
                                                               positive: Tensor([-1, 2], dtype = Bool)) {
            bf16 = cast(x, dtype = BFloat16);
            restored = cast(bf16, dtype = Float32);
            inv = 2.0 / restored;
            mask = gt(restored, zeros(shape = [1, 2], dtype = Float32));
            return inv, mask;
        }
    )");
    std::unique_ptr<Model> rdiv_model = create_model(dtype_and_rdiv, backend);
    GraphModel* rdiv_graph = dynamic_cast<GraphModel*>(rdiv_model.get());
    Tensor x_in = Tensor::from_data({1, 2}, {-2.0f, 4.0f}, backend, true);
    nn::TensorMap rdiv_outputs = rdiv_graph->forward({{"x", x_in}}, true);
    std::vector<float> rdiv_values = rdiv_outputs.at("reciprocal").data();
    check(std::abs(rdiv_values[0] - (-1.0f)) < 1e-5f && std::abs(rdiv_values[1] - 0.5f) < 1e-5f,
          "rdiv_scalar handles negative denominators accurately");
    check(rdiv_outputs.at("positive").dtype() == DType::Bool, "PascalCase Bool dtype supported");
    sum_all(rdiv_outputs.at("reciprocal")).backward();
    std::vector<float> rdiv_grad = x_in.grad();
    check(std::abs(rdiv_grad[0] - (-0.5f)) < 1e-4f && std::abs(rdiv_grad[1] - (-0.125f)) < 1e-4f,
          "rdiv_scalar backward gradient");

    // 2. Explicit = none optional tensor operands in native ops and user functions.
    const Json optional_none_def = parse_model_definition(R"(
        function project(x, weight, bias = none) {
            return linear(x, weight, bias = bias);
        }
        function main(x: Tensor([-1, 2])) -> Tensor([-1, 2]) {
            w = Parameter(shape = [2, 2], initializer = "ones");
            a = linear(x, w, none);
            b = project(x, w);
            c = project(x, w, bias = none);
            return a + b + c;
        }
    )");
    std::unique_ptr<Model> none_model = create_model(optional_none_def, backend);
    Tensor none_out = none_model->forward(Tensor::from_data({1, 2}, {1.0f, 2.0f}, backend), false);
    check(none_out.data() == std::vector<float>({9.0f, 9.0f}),
          "Explicit none accepted for optional tensor ports");

    // 3. Autocast output port reconciliation during evaluation (training == false).
    const Json autocast_def = parse_model_definition(R"(
        function main(x: Tensor([-1, 2], dtype = Float32)) -> Tensor([-1, 2], dtype = Float32) {
            return Linear(x, in_features = 2, out_features = 2);
        }
    )");
    std::unique_ptr<Model> autocast_model = create_model(autocast_def, backend);
    {
        AutocastScope scope(DType::BFloat16);
        Tensor eval_out = autocast_model->forward(Tensor::ones({1, 2}, backend), false);
        check(eval_out.dtype() == DType::Float32, "Autocast eval output reconciled to Float32 port");
    }

    // 4. Parameterless .graph session without checkpoint, and parameterized .graph requiring checkpoint.
    const std::filesystem::path stateless_path = directory / "stateless.graph";
    write(stateless_path, R"(
        function main(x: Tensor([-1, 2])) -> (doubled: Tensor([-1, 2])) {
            return x * 2.0;
        }
    )");
    InferenceSession stateless_session =
        load_model_session(stateless_path.string(), "", backend, backend == Backend::CPU ? -1 : 0);
    NamedTensors stateless_out = stateless_session.run({{"x", Tensor::from_data({1, 2}, {3.0f, -4.0f}, backend)}});
    check(stateless_out.at("doubled").data() == std::vector<float>({6.0f, -8.0f}),
          "Stateless .graph runs without checkpoint");

    const std::filesystem::path stateful_path = directory / "stateful.graph";
    write(stateful_path, R"(
        function main(x: Tensor([-1, 2])) -> Tensor([-1, 2]) {
            return Linear(x, in_features = 2, out_features = 2);
        }
    )");
    rejects([&] {
        load_model_session(stateful_path.string(), "", backend, backend == Backend::CPU ? -1 : 0);
    }, "checkpoint");
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("Expected backend and artifact directory");
        const auto backend = parse_backend(argv[1]);
        if (!backend_available(backend))
            return 77;
        const auto directory = std::filesystem::path(argv[2]);
        std::filesystem::create_directories(directory);
        invalid_tests();
        declaration_tests(backend);
        namespace_tests(backend, directory);
        training_shape_tests(backend);
        catalog_tests();
        graph_tests(backend, directory);
        function_tests(backend, directory);
        state_tests(backend, directory);
        graph_regression_tests(backend, directory);
        fusion_tests(backend, directory);
        std::cout << "ElmanGraph parsing, types, imports, gradients, checkpoints and fusion passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
