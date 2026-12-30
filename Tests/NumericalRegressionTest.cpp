#include "Core/tensor.h"
#include "Inference/LLM/DenseCache.h"
#include "Core/Graph.h"
#include "Core/TensorDispatch.h"
#include "Kernals/OperatorContracts.h"
#include "Models/LLM/Qwen2.h"
#include "IO/Safetensors.h"
#include "Core/Autocast.h"
#include "Layers/BatchNorm2d.h"
#include "Inference/LLM/Experts.h"
#include "Inference/LLM/RoutedMLP.h"
#include "Reinforcement/PPO.h"
#include "Inference/LLM/Generation.h"
#include "Inference/LLM/Sampling.h"
#include "Layers/GraphModule.h"
#include "Core/Memory.h"
#include "Core/RandomStream.h"
#include "Kernals/inference_ops.h"
#include "Kernals/recurrent_ops.h"
#include "Training/GraphTraining.h"
#include "IO/NumPy.h"
#include "Inference/GraphSession.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <limits>
#include <numeric>
#include <iostream>
#include <string>
#include <stdexcept>
#include "Optimizer/Optimizer.h"
using namespace elman;


namespace {
void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}
bool near(double a, double b, double tolerance = 2e-5) {
    return std::abs(a - b) <= tolerance;
}
class FixedLogits final : public DecoderModel
{
    DecoderConfig c;
    const Backend backend_;
    const std::vector<int> devices_;
public:
    explicit FixedLogits(Backend backend) : backend_(backend), devices_{current_device(backend)}
    {
        c.vocabulary = 2;
        c.hidden = 4;
        c.intermediate = 8;
        c.layers = 1;
        c.heads = 1;
        c.kv_heads = 1;
        c.max_positions = 8;
    }
    const DecoderConfig& config() const override { return c; }
    Backend backend() const override { return backend_; }
    DType dtype() const override { return DType::Float32; }
    int input_device() const override { return devices_.front(); }
    const std::vector<int>& device_ordinals() const override { return devices_; }
    size_t parameter_count() const override { return 0; }
    bool quantized_weights() const override { return false; }
    size_t quantization_workspace_bytes(DecoderLogits) const override { return 0; }
    DecoderOutput forward(const Tensor&, const Tensor&, const Tensor&, const DecoderCache*, bool,
                          DecoderLogits, const DecoderTrace&) const override
    {
        DecoderOutput result;
        result.logits = Tensor::from_data({1, 1, 2}, {3, 2}, backend_);
        return result;
    }
};


void modified(Tensor loss) {
    try {
        loss.backward();
    } catch (const std::exception& e) {
        check(std::string(e.what()).find("modified") != std::string::npos, "Unexpected backward failure");
        return;
    }
    throw std::runtime_error("Backward used a modified saved tensor");
}

void compare(const std::vector<float>& actual, const std::vector<float>& expected, const char* message);

void gradients(Backend backend) {
    Tensor x = Tensor::ones({2}, backend, true);
    Tensor y = Tensor::ones({2}, backend, true);
    Tensor seed = Tensor::from_data({2}, {2, 3}, backend);
    add(x, y).backward(seed);
    seed.assign({40, 50});
    check(x.grad() == std::vector<float>{2, 3} && y.grad() == x.grad(), "Aliased external backward seed");
    Tensor label = Tensor::from_int_data({1}, {0}, backend);
    Tensor loss = cross_entropy(Tensor::from_data({1, 2}, {2, 0}, backend, true), label);
    label.assign_int({1});
    modified(loss);
    Tensor ids = Tensor::from_int_data({2}, {0, 0}, backend);
    Tensor table = Tensor::ones({3}, backend, true);
    Tensor selected = sum_all(index_select(table, 0, ids));
    Tensor gathered = sum_all(gather(table, 0, ids));
    Tensor scattered = sum_all(scatter(table, 0, ids, x));
    ids.assign_int({1, 2});
    modified(selected);
    modified(gathered);
    modified(scattered);
    check(table.grad().empty(), "Mutation failure left a partial gradient");
    Tensor mask = cast(Tensor::from_int_data({2}, {1, 0}, backend), DType::Bool);
    Tensor masked = sum_all(where(mask, x, y));
    mask.assign_raw(cast(Tensor::from_int_data({2}, {0, 1}, backend), DType::Bool).raw_data());
    modified(masked);

    Tensor residual = Tensor::from_data({3}, {-1, 0, 1}, backend, true);
    sum_all(add(residual, exact_gelu(residual))).backward();
    const std::vector<float> dx = residual.grad();
    for (int i = 0; i < 3; ++i) {
        const double v = i - 1;
        const double expected = 1 + .5 * std::erfc(-v / std::sqrt(2.)) + v * std::exp(-.5 * v * v) / std::sqrt(2 * std::acos(-1.));
        check(near(dx.at(i), expected), "Exact GELU lost a residual gradient");
    }
    const Json spec = Json::parse(R"({"inputs":{"x":{"shape":[1]}},"outputs":{"out":{"shape":[1]}},
      "nodes":[{"op":"ExactGelu","inputs":["x"],"output":"branch"},{"op":"Add","inputs":["x","branch"],"output":"out"}]})");
    const InferenceSession session = make_graph_session(spec, {}, backend, backend == Backend::CPU ? -1 : 0);
    Tensor input = Tensor::zeros({1}, backend, true);
    session.run_with_grad({{"x", input}}).at("out").backward();
    check(near(input.grad().at(0), 1.5), "Imported ExactGelu gradient missing");
    Tensor extremes = Tensor::from_data({3}, {-100, 0, 100}, backend, true);
    sum_all(add(sigmoid(extremes), extremes)).backward();
    check(extremes.grad() == std::vector<float>{1, 1.25f, 1}, "Sigmoid overflow or wrong derivative at zero");
    extremes.zero_grad();
    sum_all(elman::tanh(extremes)).backward();
    check(extremes.grad() == std::vector<float>{0, 1, 0}, "Real tanh derivative");
    Tensor halves = Tensor::from_data({2, 2}, {1e-4f, 0, 1e-4f, 2}, backend, true, DType::Float16);
    sum_all(prod(halves, 0)).backward();
    const std::vector<float> product = halves.grad();
    check(near(product.at(0), .0001, 1e-7) && near(product.at(2), .0001, 1e-7) &&
          product[1] == 2 && product[3] == 0, "Product differentiated a rounded zero");

    Tensor rows = Tensor::ones({2, 4, 3}, backend, true);
    Tensor duplicates = Tensor::from_int_data({4}, {3, 0, 3, 3}, backend);
    sum_all(index_select(rows, 1, duplicates)).backward();
    for (size_t i = 0; i < rows.numel(); ++i) {
        const int row = int(i / 3 % 4);
        check(rows.grad()[i] == (row == 0 ? 1 : row == 3 ? 3 : 0), "Segmented embedding reduction");
    }
    for (int length : {31, 32, 33, 128, 129, 513}) {
        Tensor weight = Tensor::ones({2, 13, 35}, backend, true);
        std::vector<int32_t> positions(length);
        std::vector<float> counts(13);
        for (int j = 0; j < length; ++j) {
            positions[j] = (j * 7) % 13;
            ++counts[positions[j]];
        }
        sum_all(index_select(weight, 1, Tensor::from_int_data({length}, positions, backend))).backward();
        const std::vector<float> gradient = weight.grad();
        for (size_t j = 0; j < gradient.size(); ++j) {
            check(gradient[j] == counts[(j / 35) % 13], "Embedding reduction across warp boundaries");
        }
    }
    const Tensor shared = Tensor::ones({4, 2}, backend, true);
    const Tensor vectors = Tensor::ones({1, 2}, backend);
    sum_all(add(index_select(shared, 0, duplicates), reshape(linear(vectors, shared), {4, 1}))).backward();
    compare(shared.grad(), {3, 3, 2, 2, 2, 2, 5, 5}, "Tied embedding gradient");
    const Tensor raw = dispatch_tensor("index_select_backward", {4, 2},
        {Tensor::ones({4, 2}, backend, false, DType::Float16), duplicates}, {0}, DType::Float16);
    compare(raw.data(), {1, 1, 0, 0, 0, 0, 3, 3}, "Raw half indexed backward");
    Tensor tiny = Tensor::from_double_data({2}, {1e-200, 1e-200}, backend, true);
    prod(tiny, 0).backward();
    check(tiny.double_grad() == std::vector<double>{1e-200, 1e-200}, "Double product underflow");
    const Tensor a = Tensor::from_data({2, 1}, {1, 4}, backend, true);
    const Tensor b = Tensor::from_data({2, 1}, {2, 5}, backend, true);
    const Tensor c = Tensor::from_data({2, 1}, {3, 6}, backend, true);
    Tensor joined = concat({a, b, c}, 1);
    check(joined.data() == std::vector<float>{1, 2, 3, 4, 5, 6}, "Multi-input concat order");
    joined.backward(joined.detach());
    check(a.grad() == a.data() && b.grad() == b.data() && c.grad() == c.data(), "Multi-input concat backward offsets");
}

void mixed_precision(Backend backend) {
    const Tensor q = Tensor::from_data({1, 1, 1, 1}, {300}, backend, true, DType::Float16);
    const Tensor k = Tensor::from_data({1, 1, 2, 1}, {300, 0}, backend, false, DType::Float16);
    const Tensor v = Tensor::from_data({1, 1, 2, 1}, {1, 0}, backend, true, DType::Float16);
    const Tensor left = Tensor::ones({1, 1}, backend, true);
    const Tensor right = Tensor::from_data({1, 1}, {1.00031f}, backend);
    Tensor product = matmul(left, right);
    AutocastScope scope(DType::Float16);
    product.backward();
    check(left.grad() == right.data() && autocast::dtype() == DType::Float16, "Autocast rounded a backward product");
    Tensor large = scaled_dot_product_attention(q, k, v);
    check(large.data().at(0) == 1, "SDPA autocast overflow");
    large.backward();
    check(v.grad() == std::vector<float>{1, 0} && q.grad().at(0) == 0, "SDPA autocast gradients");
    const Tensor ones = Tensor::ones({1, 1, 2, 2}, backend);
    check(scaled_dot_product_attention(ones, ones, ones).data() == ones.data(), "SDPA fusion dtype mismatch");
    nn::BatchNorm2d norm(1, backend, 1e-5, 1.);
    const Tensor values = Tensor::from_data({2, 1, 1, 1}, {-300, 300}, backend, false, DType::Float16);
    norm.train(true);
    check(near(norm(values).data().front(), -1), "Batch normalization forward");
    bool found = false;
    for (const nn::NamedTensor& buffer : norm.named_buffers(true)) {
        if (buffer.name == "running_var") {
            found = true;
            check(near(buffer.value.data().front(), 180000), "Non-finite batch variance");
        }
    }
    norm.train(false);
    check(found && near(norm(cast(values, DType::Float32)).data().front(), -std::sqrt(.5)), "Batch normalization evaluation");
}

void inference(Backend backend) {
    FixedLogits model(backend);
    GenerationOptions options;
    options.max_context = 8;
    options.max_new_tokens = 1;
    options.sampling.repetition_penalty = 2;
    check(generate(model, {0}, options).ids == std::vector<int32_t>{1}, "Greedy decoding skipped repetition penalty");
    options.do_sample = true;
    options.sampling.top_k = 1;
    check(generate(model, {0}, options).ids == std::vector<int32_t>{1}, "Top-k=1 must agree with greedy");
    check(greedy_token(Tensor::from_double_data({1, 2}, {1., 1.00000001}, backend)) == 1, "Double argmax narrowed logits");
    ExpertRoutingOptions opt;
    opt.groups = 2;
    opt.selected_groups = 1;
    opt.experts = 4;
    opt.top_k = 2;
    opt.zero_masked_groups = true;
    const ExpertRoutes routes = route_experts(Tensor::from_data({1, 4}, {-1, -2, 150, 0}, backend), opt);
    check(routes.indices.int_data() == std::vector<int32_t>{2, 3}, "Softmax underflow admitted excluded expert");

    const Json definition = parse_model_definition(R"(
function main(x : Tensor([1,-1])) -> (mask : Tensor([1,1,-1,-1]))
{
    return causal_mask(x);
}
)");
    const size_t before = memory_stats(backend).tensor_bytes;
    {
        std::unique_ptr<Model> first = create_model(definition, backend);
        for (int length = 1; length <= 64; ++length) {
            first->forward(Tensor::zeros({1, length}, backend), false);
        }
        Tensor mask = first->forward(Tensor::zeros({1, 2}, backend), false);
        mask.assign({0, 0, 0, 0});
    }
    check(memory_stats(backend).tensor_bytes <= before + 4096, "Retained masks after model destruction");
    std::unique_ptr<Model> second = create_model(definition, backend);
    const Tensor result = second->forward(Tensor::zeros({1, 2}, backend), false);
    check(result.data().at(1) < -1e8f, "Causal mask contamination across models");
}

void compare(const std::vector<float>& actual, const std::vector<float>& expected, const char* message) {
    check(actual.size() == expected.size(), message);
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!near(actual[i], expected[i], 5e-5 * (1. + std::abs(expected[i])))) {
            std::cerr << message << " at " << i << " got " << actual[i] << ", expected " << expected[i] << '\n';
            throw std::runtime_error(message);
        }
    }
}

template<class Invoke>
void reject(Invoke invoke) {
    try {
        invoke();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid dense descriptor accepted");
}

void dispatch_contracts(Backend backend) {
    const Tensor x = Tensor::ones({2, 3}, backend);
    const Tensor ids = Tensor::from_int_data({2}, {0, 1}, backend);
    const Tensor column = Tensor::ones({2, 1}, backend);
    const Tensor flat = Tensor::ones({2}, backend);
    const Tensor indices = Tensor::from_int_data({3, 2}, {0, 1, 0, 1, 0, 1}, backend);
    reject([&] {
        dispatch_tensor("sdpa_gradient", x.shape(), {x, cast(indices, DType::Float32)},
                        {0x3f800000, 0, 0, 0, 0x3f800000});
    });
    reject([&] {
        dispatch_tensor("log_sigmoid", {3, 3}, {x}, {});
    });
    reject([&] {
        dispatch_tensor("expert_pair", {2, 1, 2}, {Tensor::ones({1, 2, 1}, backend)}, {1});
    });
    reject([&] {
        dispatch_tensor("expert_pair", {2, 1, 2}, {reshape(x, {1, 2, 3}), flat}, {1});
    });
    reject([&] {
        dispatch_tensor("index_select_backward", {3, 2}, {x, ids}, {0});
    });
    reject([&] {
        dispatch_tensor("gather_grad", {2, 3}, {x, indices}, {1});
    });
    reject([&] {
        dispatch_tensor("reduce_grad", {2, 3}, {x, flat, column}, {1, 0, 4});
    });
    reject([&] {
        dispatch_tensor_into("axis_write", x, {contiguous_view(x, {1, 3})}, {0, 1});
    });
    Tensor source = Tensor::from_data({2, 3, 2}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, backend, true);
    Tensor rotated = permute(source, {2, 0, 1});
    compare(rotated.data(), {0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11}, "Strided permutation row base");
    rotated.backward(rotated.detach());
    compare(source.grad(), source.data(), "Inverse permutation gradient");
    check(permute(Tensor::zeros({2, 0, 3}, backend), {0, 2, 1}).numel() == 0, "Empty permutation row");
    const Tensor destinations = Tensor::from_int_data({2, 3, 1}, {1, 1, 0, 0, 1, 0}, backend);
    const Tensor updates = Tensor::from_data({2, 3, 1}, {1, 2, 3, 4, 5, 6}, backend);
    const Tensor base = Tensor::zeros({2, 2, 2}, backend);
    compare(scatter(base, 1, destinations, updates).data(), {3, 0, 2, 0, 6, 0, 5, 0},
            "Scatter must keep row boundaries and the last duplicate update");
    Tensor destination = Tensor::ones(base.shape(), backend);
    compare(scatter(destination, 1, destinations, updates).data(), {3, 1, 2, 1, 6, 1, 5, 1},
            "Scatter must copy the base into every untouched output");
    dispatch_tensor_into("scatter", destination, {destination, destinations, updates}, {1});
    compare(destination.data(), {3, 1, 2, 1, 6, 1, 5, 1}, "In-place scatter lost untouched values");
    reject([&] {
        const Tensor index = Tensor::from_int_data({2, 3}, {0, 1, 2, 0, 1, 2}, backend);
        dispatch_tensor_into("scatter", x, {x, index, x}, {1});
    });
    reject([&] {
        dispatch_tensor("scatter", {2, 3}, {x, indices, column}, {1});
    });
    reject([&] {
        dispatch_tensor("scatter", {2, 3}, {x, indices, Tensor::ones({3, 2}, backend)}, {1});
    });
    reject([&] {
        dispatch_tensor("argsort", {2, 2}, {x}, {1, 1, 1}, DType::Int32);
    });
    reject([&] {
        dispatch_tensor("argsort", {1, 3}, {x}, {0, 1, 1}, DType::Int32);
    });
    reject([&] {
        dispatch_tensor("argsort", {2, 4}, {x}, {1, 1, 4}, DType::Int32);
    });
    reject([&] {
        shape_element_count({0, 65536, 65536});
    });
    check(shape_element_count({2, 0, 3}) == 0, "Ordinary empty dimension was rejected");
}

void activation_and_product_limits(Backend backend) {
    Tensor x = Tensor::from_data({3}, {-1e20f, 0, 1e20f}, backend, true);
    sum_all(gelu(x)).backward();
    compare(x.grad(), {0, .5f, 1}, "Saturated GELU derivative");
    Tensor wide = Tensor::from_double_data({2}, {-1e200, 1e200}, backend, true);
    sum_all(gelu(wide)).backward();
    check(wide.double_grad() == std::vector<double>{0, 1}, "Saturated Double GELU derivative");
    Tensor tail = Tensor::from_data({1}, {-6}, backend, true);
    Tensor exact = exact_gelu(tail);
    exact.backward();
    const double cdf = .5 * std::erfc(6. / std::sqrt(2.));
    check(near(exact.data()[0], -6. * cdf, 1e-13) &&
          near(tail.grad()[0], cdf - 6. * std::exp(-18.) / std::sqrt(2. * std::acos(-1.)), 1e-13),
          "Exact GELU lost the negative tail");

    Tensor zeros = Tensor::from_data({4}, {1e20f, 1e20f, 0, 0}, backend, true);
    Tensor zero = prod(zeros, 0);
    zero.backward();
    check(zero.data()[0] == 0 && zeros.grad() == std::vector<float>(4), "Product overflow before two zeros");
    for (int stride : {1, 128}) {
        std::vector<float> data(4 * stride, 1.f);
        data[0] = data[stride] = 1e-30f;
        data[2 * stride] = data[3 * stride] = 1e30f;
        Tensor input = Tensor::from_data({int(data.size())}, data, backend, true);
        Tensor value = prod(input, 0);
        value.backward();
        check(near(value.data()[0], 1.), "Product intermediate exponent range");
        const std::vector<float> dx = input.grad();
        for (size_t i = 0; i < data.size(); ++i) {
            check(near(double(dx[i]) * data[i], 1.), "Product gradient intermediate exponent range");
        }
    }
    Tensor doubles = Tensor::from_double_data({4, 2}, {1e-200, 1e200, 1e-200, 1e200,
                                                      1e200, 1e-200, 1e200, 1e-200}, backend, true);
    Tensor products = prod(doubles, 0, true);
    products.backward(Tensor::from_double_data({1, 2}, {2., -3.}, backend));
    const std::vector<double> dx = doubles.double_grad(), input = doubles.double_data();
    for (double value : products.double_data()) {
        check(near(value, 1., 1e-14), "Strided Double product");
    }
    for (size_t i = 0; i < input.size(); ++i) {
        check(near(dx[i] * input[i], i % 2 == 0 ? 2. : -3., 1e-14), "Strided Double product gradient");
    }
    std::vector<float> factors(32, 1024.f);
    std::fill_n(factors.begin(), 16, 1.f / 1024.f);
    Tensor low = Tensor::from_data({32}, factors, backend, true, DType::Float8E5M2);
    Tensor low_result = prod(low, 0);
    check(low_result.data()[0] == 1.f, "Float8 product intermediate range");
    low_result.backward();
    const std::vector<float> low_gradient = low.grad();
    for (size_t i = 0; i < factors.size(); ++i) {
        check(low_gradient[i] * factors[i] == 1.f, "Float8 product derivative");
    }
    Tensor special = Tensor::from_data({3}, {0, -2, 3}, backend, true);
    prod(special, 0).backward();
    compare(special.grad(), {-6, 0, 0}, "Exclusive product at a single zero");

    std::vector<float> rows(3 * 512, 1.f);
    rows[73] = rows[512 + 37] = rows[512 + 491] = rows[1024 + 10] = 0;
    rows[511] = -2;
    rows.back() = std::numeric_limits<float>::infinity();
    Tensor factors_with_zeros = Tensor::from_data({3, 512}, rows, backend, true);
    Tensor y = prod(factors_with_zeros, -1);
    const std::vector<float> result = y.data();
    check(result[0] == 0 && std::signbit(result[0]) && result[1] == 0 && std::isnan(result[2]),
          "Long products must preserve signed zero and zero times infinity");
    y.backward(Tensor::ones({3}, backend));
    const std::vector<float> grad = factors_with_zeros.grad();
    std::vector<float> expected(1024);
    expected[73] = -2;
    check(std::equal(expected.begin(), expected.end(), grad.begin()) &&
          std::isinf(grad[1034]) && grad.back() == 0 && std::isnan(grad[1024]), "Long product exclusions");
}

void routing_limits(Backend backend) {
    ExpertRoutingOptions options;
    options.experts = 3;
    options.top_k = 2;
    options.score = ExpertScore::Sigmoid;
    options.normalize = true;
    options.normalization_epsilon = 0;
    const Tensor logits = Tensor::from_data({2, 3}, {-120, -110, -111, 20, 30, 25}, backend);
    ExpertRoutes routes = route_experts(logits, options);
    check(routes.indices.int_data() == std::vector<int32_t>{1, 2, 1, 2}, "Saturated sigmoid ranking");
    compare(routes.weights.data(), {.7310586f, .2689414f, .5f, .5f}, "Normalized sigmoid tail");
    options.score = ExpertScore::Softmax;
    const Tensor bias = Tensor::from_data({3}, {-2, 1, 1}, backend);
    routes = route_experts(Tensor::from_data({1, 3}, {0, -120, -121}, backend), options, bias);
    check(routes.indices.int_data() == std::vector<int32_t>{1, 2}, "Corrected routing selection");
    compare(routes.weights.data(), {.7310586f, .2689414f}, "Correction changed normalized softmax weights");
    options.normalization_epsilon = .25f;
    options.scale = 2;
    routes = route_experts(Tensor::from_data({1, 3}, {0, 0, 0}, backend), options, bias);
    compare(routes.weights.data(), {8.f / 11, 8.f / 11}, "Scaled epsilon must use all-expert probabilities");
    const Tensor equal = Tensor::zeros({1, 3}, backend);
    compare(route_experts(equal, options).weights.data(), {8.f / 11, 8.f / 11}, "Unrestricted top-k lost epsilon");
    options.normalization_epsilon = 1e-20f;
    const float absent = -std::numeric_limits<float>::infinity();
    const Tensor unrestricted = Tensor::from_data({2, 3}, {2, 1, 0, absent, absent, absent}, backend);
    compare(route_experts(unrestricted, options).weights.data(), {1.4621172f, .5378828f, 0, 0},
            "Selected-logit softmax and empty rows");
    options.experts = 4;
    options.groups = 2;
    options.group_score = ExpertGroupScore::TopTwo;
    options.score = ExpertScore::Sigmoid;
    options.normalization_epsilon = 0;
    options.scale_normalized = false;
    routes = route_experts(Tensor::from_data({1, 4}, {-110, -130, -110.5f, -110.5f}, backend), options);
    check(routes.indices.int_data() == std::vector<int32_t>{2, 3}, "Top-two groups must compare probability sums");
    compare(routes.weights.data(), {.5f, .5f}, "Normalized top-two groups");
    const Tensor tail = Tensor::from_data({1, 4}, {-130, -120, -110, -111}, backend);
    for (float offset : {0.f, 4.f}) {
        const Tensor uniform = Tensor::from_data({4}, std::vector<float>(4, offset), backend);
        routes = route_experts(tail, options, uniform);
        check(routes.indices.int_data() == std::vector<int32_t>{2, 3}, "Uniform bias changed sigmoid group ranking");
        compare(routes.weights.data(), {.7310586f, .2689414f}, "Uniform correction entered sigmoid weights");
    }
    const float blocked = -std::numeric_limits<float>::infinity();
    options.score = ExpertScore::Softmax;
    const Tensor scores = Tensor::from_data({3, 4}, {1e8f, 0, 1e8f, 1e8f, blocked, blocked, 1, 0,
                                                    blocked, blocked, 1, blocked}, backend);
    routes = route_experts(scores, options);
    check(routes.indices.int_data() == std::vector<int32_t>{2, 3, 2, 3, 2, 3}, "Top-two offset and empty groups");
    compare(routes.weights.data(), {.5f, .5f, .7310586f, .2689414f, 1, 0}, "Top-two group weights");
    options.group_score = ExpertGroupScore::Maximum;
    routes = route_experts(scores, options);
    check(routes.indices.int_data() == std::vector<int32_t>{0, 1, 2, 3, 2, 3}, "An excluded expert filled a blocked slot");

    options.experts = 6;
    options.groups = 3;
    options.selected_groups = 2;
    options.top_k = 4;
    options.group_score = ExpertGroupScore::TopTwo;
    routes = route_experts(Tensor::from_data({1, 6}, {0, -1, -150, -170, -150.25f, -150.25f}, backend), options);
    check(routes.indices.int_data() == std::vector<int32_t>{0, 1, 4, 5}, "Nonwinning group scores underflowed");

    const Tensor distant = Tensor::from_data({3, 6}, {1e8f, 1e8f, 0, -1, 1, 1,
        1e8f, 1e8f, 0, -100, 0, 0, 0, 0, -1e8f, -2e8f, -1e8f, -1e8f}, backend);
    routes = route_experts(distant, options);
    check(routes.indices.int_data() == std::vector<int32_t>{0, 1, 4, 5, 0, 1, 4, 5, 0, 1, 4, 5},
          "A distant winning group erased the ordering at the cutoff");
    options.selected_groups = 1;
    options.top_k = 2;
    const Tensor missing = Tensor::from_data({2, 6}, {blocked, blocked, blocked, blocked, blocked, blocked,
                                                      blocked, blocked, 1, 2, 3, 4}, backend);
    const Tensor favor_blocked = Tensor::from_data({6}, {10, 10, 0, 0, 0, 0}, backend);
    for (ExpertScore score : {ExpertScore::Softmax, ExpertScore::Sigmoid}) {
        options.score = score;
        for (float epsilon : {0.f, 1e-20f}) {
            options.normalization_epsilon = epsilon;
            routes = route_experts(missing, options, favor_blocked);
            check(routes.indices.int_data() == std::vector<int32_t>{0, 1, 0, 1}, "Blocked group selection");
            compare(routes.weights.data(), {0, 0, 0, 0}, "Blocked experts must contribute zero");
        }
    }
    const Tensor saturated = Tensor::from_data({2, 6}, {18, 18, 22, 22, 1, 2, 40, 40, 60, 41, -10, 20}, backend);
    routes = route_experts(saturated, options);
    check(routes.indices.int_data() == std::vector<int32_t>{2, 3, 2, 3}, "Positive sigmoid group saturation");
    const Tensor symmetric = Tensor::from_data({3, 6}, {0, 0, 1, -1, 3, -3, 1, -1, 0, 0, 2, -2,
                                                       18, -40, 22, -40, -30, -30}, backend);
    routes = route_experts(symmetric, options);
    check(routes.indices.int_data() == std::vector<int32_t>{0, 1, 0, 1, 2, 3}, "Symmetric sigmoid groups and mixed tails");
    options.score = ExpertScore::Softmax;
    options.groups = options.selected_groups = 1;
    options.top_k = 7;
    for (int width : {17, 129, 513, 1024, 1025}) {
        options.experts = width;
        std::vector<float> values(3 * width);
        std::vector<int32_t> expected, order(width);
        for (int row = 0; row < 3; ++row) {
            const int start = row * width;
            for (int j = 0; j < width; ++j) {
                values[start + j] = float((j * 31 + row * 7) % 13 - 6);
            }
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int i, int j) {
                return values[start + i] > values[start + j];
            });
            expected.insert(expected.end(), order.begin(), order.begin() + options.top_k);
        }
        routes = route_experts(Tensor::from_data({3, width}, values, backend), options);
        check(routes.indices.int_data() == expected, "Expert top-k row stride or stable ties");
    }
}

void attention_limits(Backend backend) {
    const Tensor ones = Tensor::ones({2, 1, 64}, backend);
    // A single row from each of two heads whose full planes are 2^32 apart.
    std::vector<int> attrs{42, 0, 0x3f000000, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1 << 26, 64};
    const std::vector<float> mask = dispatch_tensor("dropout", ones.shape(), {ones}, attrs).data();
    check(!std::equal(mask.begin(), mask.begin() + 64, mask.begin() + 64), "Dropout counter repeated across heads");
    const std::vector<float> dense = dropout(Tensor::ones({64}, backend), .5, 42).data();
    check(std::equal(dense.begin(), dense.end(), mask.begin()), "Dense dropout stream changed");
    attrs[9] = 1;
    check(dispatch_tensor("dropout", ones.shape(), {ones}, attrs).data() == mask, "Dropout backward counter replay");
    attrs[9] = 0;
    attrs[10] = 1;
    const std::vector<float> next = dispatch_tensor("dropout", ones.shape(), {ones}, attrs).data();
    attrs[10] = 0;
    attrs[11] = 2;
    const Tensor pair = Tensor::ones({2, 2, 64}, backend);
    const std::vector<float> joint = dispatch_tensor("dropout", pair.shape(), {pair}, attrs).data();
    for (int h = 0; h < 2; ++h) {
        check(std::equal(joint.begin() + 128 * h, joint.begin() + 128 * h + 64, mask.begin() + 64 * h) &&
              std::equal(joint.begin() + 128 * h + 64, joint.begin() + 128 * (h + 1), next.begin() + 64 * h),
              "Dropout stream depends on tile height");
    }
    // With one key the probability is exactly one. Each two-row dV
    // partial exceeds half precision, while their sum is exactly zero.
    const Tensor query = Tensor::zeros({1, 1, 4, 1}, backend, false, DType::Float16);
    const Tensor key = Tensor::zeros({1, 1, 1, 1}, backend, false, DType::Float16);
    Tensor value = Tensor::ones(key.shape(), backend, true, DType::Float16);
    const Tensor bias = Tensor::zeros({}, backend, false, DType::Float16);
    const Tensor seed = Tensor::from_data(query.shape(), {40000, 40000, -40000, -40000}, backend, false, DType::Float16);
    for (int tile : {1, 2, 4}) {
        value.zero_grad();
        tiled_attention(query, key, value, bias, 1., tile).backward(seed);
        check(value.grad() == std::vector<float>{0}, "Half dV overflow before tile cancellation");
        const DType dtype = DType::Float16;
        Tensor q = Tensor::ones({1, 2, 4, 1}, backend, true, dtype);
        Tensor k = Tensor::zeros({1, 1, 2, 1}, backend, true, dtype);
        Tensor v = Tensor::from_data({1, 1, 2, 1}, {4, -4}, backend, true, dtype);
        Tensor m = Tensor::zeros({1, 2}, backend, true, dtype);
        Tensor y = tiled_attention(q, k, v, m, 1., tile);
        y.backward(Tensor::from_data(q.shape(), {40000, 40000, -39968, -39968, 40000, 40000, -39968, -39968}, backend, false, dtype));
        compare(q.grad(), std::vector<float>(8), "Half tile query gradient");
        compare(k.grad(), {256, -256}, "Half tile grouped key gradient");
        compare(v.grad(), {64, 64}, "Half tile grouped value gradient");
        compare(m.grad(), {256, -256}, "Half tile broadcast mask gradient");
    }
    {
        const DType half = DType::Float16;
        Tensor q = Tensor::ones({1, 2, 2, 1}, backend, true, half);
        Tensor k = Tensor::zeros({1, 1, 2, 1}, backend, true, half);
        Tensor v = Tensor::from_data(k.shape(), {4, -4}, backend, true, half);
        Tensor y = scaled_dot_product_attention(q, k, v, {}, 0., false, 1., true);
        y.backward(Tensor::from_data(q.shape(), {40000, 40000, -39968, -39968}, backend, false, half));
        compare(k.grad(), {128, -128}, "Half SDPA rounded dK before reducing shared heads");
        compare(v.grad(), {32, 32}, "Half SDPA shared value gradient");
        Tensor single = Tensor::ones({1, 1, 1, 1}, backend, true, half);
        y = scaled_dot_product_attention(q, Tensor::zeros(single.shape(), backend, false, half), single,
                                         {}, 0., false, 1., true);
        y.backward(Tensor::from_data(q.shape(), {40000, 40000, -40000, -40000}, backend, false, half));
        compare(single.grad(), {0}, "Half SDPA overflow before shared head cancellation");
    }
    for (int rows : {1, 1025}) {
        Tensor q = Tensor::from_data({rows, 1}, std::vector<float>(rows, -1e25f), backend, true);
        const Tensor k = Tensor::from_data({1024, 1}, std::vector<float>(1024, 1e25f), backend);
        const Tensor v = Tensor::ones({1024, 1}, backend);
        Tensor y = scaled_dot_product_attention(q, k, v);
        y.backward(Tensor::ones(y.shape(), backend));
        compare(y.data(), std::vector<float>(rows), "SDPA negative-infinity row");
        compare(q.grad(), std::vector<float>(rows), "SDPA negative-infinity row gradient");
    }
}

void masked_attention_gradients(Backend backend) {
    // The upstream product overflows only for keys with zero probability.
    const float blocked = -std::numeric_limits<float>::infinity();
    const std::vector<float> dropout_mask = dropout(Tensor::ones({1, 1024}, backend), .5, 17).data();
    const std::vector<float>::const_iterator dropped = std::find(dropout_mask.begin(), dropout_mask.end(), 0.f);
    check(dropped != dropout_mask.end(), "Missing dropped position");
    for (int rows : {1, 1025}) {
        for (bool keep : {false, true}) {
            Tensor q = Tensor::ones({rows, 1}, backend, true);
            Tensor k = Tensor::ones({1024, 1}, backend, true);
            std::vector<float> values(1024, 1e25f), mask(1024, blocked);
            values[0] = 1;
            mask[0] = keep ? 0.f : blocked;
            Tensor v = Tensor::from_data({1024, 1}, values, backend, true);
            Tensor m = Tensor::from_data({1, 1024}, mask, backend, true);
            Tensor y = scaled_dot_product_attention(q, k, v, m);
            y.backward(Tensor::from_data({rows, 1}, std::vector<float>(rows, 1e25f), backend));
            compare(y.data(), std::vector<float>(rows, float(keep)), "Masked SDPA output");
            compare(q.grad(), std::vector<float>(rows), "Masked SDPA query gradient");
            compare(k.grad(), std::vector<float>(1024), "Masked SDPA key gradient");
            compare(m.grad(), std::vector<float>(1024), "Masked SDPA mask gradient");
            std::vector<float> expected(1024);
            expected[0] = keep ? rows * 1e25f : 0.f;
            compare(v.grad(), expected, "Masked SDPA value gradient");
        }
        for (double probability : {.5, 1.}) {
            Tensor q = Tensor::ones({rows, 1}, backend, true);
            Tensor k = Tensor::ones({1024, 1}, backend, true);
            std::vector<float> values(1024), seed(rows);
            values[dropped - dropout_mask.begin()] = 1e25f;
            seed[0] = 1e25f;
            Tensor v = Tensor::from_data({1024, 1}, values, backend, true);
            Tensor y = scaled_dot_product_attention(q, k, v, {}, probability, false, 1., false, 17);
            y.backward(Tensor::from_data({rows, 1}, seed, backend));
            compare(q.grad(), std::vector<float>(rows), "Dropped SDPA query gradient");
            compare(k.grad(), std::vector<float>(1024), "Dropped SDPA key gradient");
            std::vector<float> expected(1024);
            if (probability < 1.) {
                for (int i = 0; i < 1024; ++i) {
                    expected[i] = dropout_mask[i] * seed[0] / 1024;
                }
            }
            compare(v.grad(), expected, "Dropped SDPA value gradient");
        }
    }
    Tensor uniform = Tensor::ones({1, 1024}, backend, true);
    softmax(uniform, -1).backward(Tensor::from_data({1, 1024}, std::vector<float>(1024, 1e25f), backend));
    compare(uniform.grad(), std::vector<float>(1024), "Constant softmax gradient");
    Tensor x = Tensor::from_double_data({2, 2}, {1, blocked, blocked, 1}, backend, true);
    softmax(x, 0).backward(Tensor::from_double_data({2, 2}, {1, -blocked, -blocked, 2}, backend));
    check(x.double_grad() == std::vector<double>(4), "Strided softmax gradient at zero probability");
}

void shared_attention_heads(Backend backend) {
    Tensor q = Tensor::uniform({2, 6, 5, 4}, -.7, .7, 31, backend, true);
    Tensor k = Tensor::uniform({2, 2, 7, 4}, -.7, .7, 32, backend, true);
    Tensor v = Tensor::uniform({2, 2, 7, 3}, -.7, .7, 33, backend, true);
    Tensor m = Tensor::uniform({1, 6, 1, 7}, -.1, .1, 34, backend, true);
    const Tensor dy = Tensor::uniform({2, 6, 5, 3}, -.7, .7, 35, backend);
    Tensor output = tiled_attention(q, k, v, m, 2., 2);
    output.backward(dy);
    const std::vector<float> dq = q.grad(), dk = k.grad(), dv = v.grad(), dm = m.grad();
    q.zero_grad();
    k.zero_grad();
    v.zero_grad();
    m.zero_grad();
    const Tensor keys = reshape(expand(unsqueeze(k, 2), {2, 2, 3, 7, 4}), {2, 6, 7, 4});
    const Tensor values = reshape(expand(unsqueeze(v, 2), {2, 2, 3, 7, 3}), {2, 6, 7, 3});
    Tensor reference = matmul(softmax(add(mul(matmul_transposed(q, keys), .5), m)), values);
    reference.backward(dy);
    compare(output.data(), reference.data(), "Grouped attention output");
    compare(dq, q.grad(), "Grouped attention dQ");
    compare(dk, k.grad(), "Grouped attention dK");
    compare(dv, v.grad(), "Grouped attention dV");
    compare(dm, m.grad(), "Grouped attention mask reduction");
}

void causal_tiles(Backend backend) {
    // Uniform scores make the first key's weight the reciprocal prefix length.
    constexpr int rows = 513, columns = 1024;
    const Tensor q = Tensor::zeros({1, 2, rows, 1}, backend);
    const Tensor k = Tensor::zeros({1, 1, columns, 1}, backend);
    std::vector<float> values(columns), seed(2 * rows), expected(2 * rows);
    values[0] = 1;
    Tensor v = Tensor::from_data(k.shape(), values, backend, true);
    Tensor y = scaled_dot_product_attention(q, k, v, {}, 0., true);
    for (int i = 0; i < 2 * rows; ++i) {
        expected[i] = 1.f / (i % rows + 1);
    }
    compare(y.data(), expected, "Causal SDPA reset the query index at a tile boundary");
    seed[rows - 1] = seed.back() = 1;
    y.backward(Tensor::from_data(y.shape(), seed, backend));
    std::fill_n(values.begin(), rows, 2.f / rows);
    compare(v.grad(), values, "Causal SDPA backward used the wrong query tile");
}

void attention_tiles(Backend backend) {
    for (bool large : {false, true}) {
        const int rows = large ? 513 : 5;
        const int columns = large ? 1024 : 6;
        Tensor q = Tensor::uniform({1, 2, rows, 2}, -.7, .7, 3, backend, true);
        Tensor k = Tensor::uniform({1, 1, columns, 2}, -.7, .7, 4, backend, true);
        Tensor v = Tensor::uniform({1, 1, columns, 3}, -.7, .7, 5, backend, true);
        Tensor m = Tensor::uniform({rows, columns}, -.1, .1, 6, backend, true);
        Tensor seed = Tensor::uniform({1, 2, rows, 3}, -.7, .7, 7, backend);
        const size_t baseline = memory_stats(backend).tensor_bytes;
        Tensor out = large ? scaled_dot_product_attention(q, k, v, m, .2, false, .5, false, 42) :
                             tiled_attention(q, k, v, m, 2., 2, true, 1);
        if (large) {
            check(memory_stats(backend).tensor_bytes < baseline + size_t(rows) * columns * sizeof(float),
                  "Retained the complete attention matrix");
        }
        out.backward(seed);
        const std::vector<float> dq = q.grad(), dk = k.grad(), dv = v.grad(), dm = m.grad();
        q.zero_grad();
        k.zero_grad();
        v.zero_grad();
        m.zero_grad();
        Tensor mask = m;
        if (!large) {
            Tensor exclude = triu(Tensor::ones({rows, columns}, backend, false, DType::Bool), 2);
            mask = where(exclude, Tensor::from_data({}, {-1e30f}, backend), m);
        }
        const Tensor weights = softmax(add(mul(matmul_transposed(q, k), .5), mask));
        Tensor dense = matmul(large ? dropout(weights, .2, 42) : weights, v);
        dense.backward(seed);
        compare(out.data(), dense.data(), "Attention tile output");
        compare(dq, q.grad(), "Attention query VJP");
        compare(dk, k.grad(), "Attention key VJP");
        compare(dv, v.grad(), "Attention value VJP");
        compare(dm, m.grad(), "Attention mask VJP");
        if (large) {
            Tensor none = Tensor::zeros({1, columns}, backend, false, DType::Bool);
            Tensor ys = scaled_dot_product_attention(q, k, v, none);
            q.zero_grad();
            ys.backward(seed);
            compare(ys.data(), std::vector<float>(ys.numel()), "Fully masked output");
            compare(q.grad(), std::vector<float>(q.numel()), "Fully masked gradient");
        }
    }
}

void dense_cache(Backend backend) {
    Tensor base = Tensor::from_data({1, 2, 1, 1}, {1, 101}, backend);
    Tensor cache = base;
    int copied = 0;
    for (int used = 1; used < 65; ++used) {
        const Tensor token = Tensor::from_data({1, 2, 1, 1}, {float(used + 1), float(used + 101)}, backend);
        const Tensor next = detail::append_cache(cache, token, 2, used, 65);
        if (cache.node()->value != next.node()->value) {
            copied += cache.shape()[2];
        }
        check(next.shape()[2] >= used + 1 && next.shape()[2] <= 65, "Cache capacity outside request bounds");
        cache = next;
    }
    check(copied < 2 * 65, "Quadratic cache growth");
    const std::vector<float> values = cache.data();
    for (int t = 0; t < 65; ++t) {
        check(values[t] == t + 1 && values[t + 65] == t + 101, "Cache write crossed heads");
    }
    const Tensor left = detail::append_cache(base, base, 2, 1, 0);
    const Tensor right = detail::append_cache(base, mul(base, 2.), 2, 1, 0);
    check(left.data() == std::vector<float>{1, 1, 101, 101} && right.data() == std::vector<float>{1, 2, 101, 202},
          "Cache snapshots aliased");
    const Tensor latent = detail::latent_prefix(reshape(cache, {1, 65, 2}), 1);
    check(latent.data() == std::vector<float>{1, 2}, "Latent prefix included slack");
}

void decode_projections(Backend backend) {
    for (DType dtype : {DType::Float32, DType::Float16, DType::BFloat16}) {
        const Tensor source = Tensor::uniform({5, 35}, -.25, .25, 23, backend);
        const Tensor scale = Tensor::from_data({3}, {.0625f, .125f, .03125f}, backend);
        const Tensor zero = Tensor::from_int_data({5, 1}, {4, 2, 3, 3, 7}, backend);
        const Tensor input = Tensor::ones({1, 1, 35}, backend, false, dtype);
        const Tensor bias = Tensor::ones({5}, backend, false, dtype);
        for (DType storage : {DType::QInt8, DType::QUInt4}) {
            const QuantizedTensor weight = QuantizedTensor::quantize(source, storage, scale, zero, 16);
            const Tensor decoded = weight.dequantize(dtype);
            Tensor scratch = Tensor::ones(source.shape(), backend, false, dtype);
            const Tensor result = weight.linear(input, bias, scratch);
            const Tensor packed = weight.packed_linear(input, {2, 0, 3}, bias, scratch);
            check(result.shape() == Shape{1, 1, 5} && packed.shape() == Shape{5}, "Invalid GEMV shapes");
            compare(result.data(), linear(input, decoded, bias).data(), "Affine decode");
            compare(packed.data(), packed_linear(input, decoded, {2, 0, 3}, bias).data(), "Packed affine decode");
            compare(scratch.data(), std::vector<float>(scratch.numel(), 1), "Decode materialized weights");
            const Tensor batch = Tensor::ones({3, 35}, backend, false, dtype);
            compare(weight.linear(batch, bias, scratch).data(), linear(batch, decoded, bias).data(), "Prefill fallback");
            compare(scratch.data(), decoded.data(), "Prefill did not use supplied workspace");
        }
    }
}

void expert_dispatch(Backend backend) {
    const int h = 7, d = 9;
    std::vector<detail::ExpertMLP> experts;
    for (int e = 0; e < 4; ++e) {
        const Tensor gate = Tensor::uniform({d, h}, -.75, .75, 31 + e, backend);
        const Tensor up = Tensor::uniform({d, h}, -.75, .75, 41 + e, backend);
        const Tensor down = Tensor::uniform({h, d}, -.75, .75, 51 + e, backend);
        const Tensor scale = Tensor::from_data({3}, {.125f, .25f, .125f}, backend);
        const Tensor zero = Tensor::from_int_data({}, {7}, backend);
        experts.push_back({ProjectionWeight(gate), ProjectionWeight(QuantizedTensor::quantize(up, DType::QUInt4, scale, zero, 3)),
                           ProjectionWeight(down)});
    }
    const std::function<Tensor(int, const Tensor&)> apply = [&](int id, const Tensor& x) {
        const detail::ExpertMLP& layer = experts.at(id);
        return layer.down.linear(silu_mul(layer.gate.linear(x, {}, {}), layer.up.linear(x, {}, {})), {}, {});
    };
    ExpertRoutingOptions options;
    options.groups = 2;
    options.selected_groups = 1;
    options.group_score = ExpertGroupScore::TopTwo;
    options.experts = 4;
    options.top_k = 2;
    for (int tokens : {1, 11}) {
        const Tensor x = Tensor::uniform({tokens, h}, -1, 1, 19, backend);
        const Tensor logits = Tensor::uniform({tokens, 4}, -1, 1, 47, backend);
        const ExpertRoutes routes = route_experts(logits, options);
        const Tensor expected = evaluate_experts(x, routes, apply);
        const std::vector<int32_t> ids = routes.indices.int_data();
        const std::vector<float> weights = routes.weights.data();
        std::vector<float> reference(tokens * h);
        for (int i = 0; i < tokens * 2; ++i) {
            const std::vector<float> result = apply(ids[i], slice(x, 0, i / 2, i / 2 + 1)).data();
            for (int j = 0; j < h; ++j) {
                reference[(i / 2) * h + j] += result[j] * weights[i];
            }
        }
        compare(expected.data(), reference, "Expert inverse permutation");
#ifdef ELMAN_HAS_CUDA
        if (backend == Backend::CUDA) {
            const std::shared_ptr<const detail::CudaExpertTable> table = detail::prepare_experts(experts, x.dtype(), h, d);
            ExecutionStream stream(backend);
            StreamScope scope(stream, true, true);
            const ExpertRoutes device_routes = route_experts(logits, options);
            const Tensor actual = detail::routed_mlp(*table, x, device_routes);
            const HostStagingStats stats = stream.host_staging_stats();
            check(stats.downloads == 0 && stats.fallbacks == 0, "Host transfer during device routing");
            compare(actual.data(), reference, "Device routed MLP");
            check(stream.host_staging_stats().downloads > 0, "Inactive transfer counter");
            const ExpertRoutes invalid{Tensor::from_int_data({tokens, 2}, std::vector<int32_t>(tokens * 2, -1), backend),
                                       Tensor::ones({tokens, 2}, backend), 4};
            compare(detail::routed_mlp(*table, x, invalid).data(), std::vector<float>(tokens * h),
                    "An invalid device route reused a previous projection");
        }
#endif
    }
    for (const std::vector<int32_t>& bad : {std::vector<int32_t>{2, 2}, std::vector<int32_t>{1, 4}}) {
        const ExpertRoutes routes{Tensor::from_int_data({1, 2}, bad, backend), Tensor::ones({1, 2}, backend), 4};
        bool rejected = false;
        try {
            evaluate_experts(Tensor::ones({1, h}, backend), routes, apply);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "Invalid external expert IDs accepted");
    }
}

// A tiny deterministic GQA decoder exercises both attention implementations
// with non-power-of-two prompts, reserved capacity and multiple growth steps.
void decoder_cache(Backend backend, const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "config.json") << R"({"model_type":"qwen2","vocab_size":13,"hidden_size":8,
        "num_hidden_layers":1,"intermediate_size":12,"num_attention_heads":2,"num_key_value_heads":1,
        "max_position_embeddings":64,"tie_word_embeddings":true})";
    std::map<std::string, Tensor> weights;
    const std::string layer = "model.layers.0.";
    weights.emplace("model.embed_tokens.weight", Tensor::uniform({13, 8}, -.5, .5, 2));
    weights.emplace("model.norm.weight", Tensor::ones({8}));
    weights.emplace(layer + "input_layernorm.weight", Tensor::ones({8}));
    weights.emplace(layer + "post_attention_layernorm.weight", Tensor::ones({8}));
    uint32_t seed = 21;
    for (const std::string& projection : {"q_proj", "k_proj", "v_proj"}) {
        const int size = projection == "q_proj" ? 8 : 4;
        const std::string name = layer + "self_attn." + projection;
        weights.emplace(name + ".weight", Tensor::uniform({size, 8}, -.3, .3, seed++));
        weights.emplace(name + ".bias", Tensor::uniform({size}, -.3, .3, seed++));
    }
    weights.emplace(layer + "self_attn.o_proj.weight", Tensor::uniform({8, 8}, -.3, .3, seed++));
    weights.emplace(layer + "mlp.gate_proj.weight", Tensor::uniform({12, 8}, -.3, .3, seed++));
    weights.emplace(layer + "mlp.up_proj.weight", Tensor::uniform({12, 8}, -.3, .3, seed++));
    weights.emplace(layer + "mlp.down_proj.weight", Tensor::uniform({8, 12}, -.3, .3, seed++));
    save_safetensors(dir / "model.safetensors", weights);
    for (bool tiled : {true, false}) {
        Qwen2 model(dir.string(), backend, DType::Float32, true, true, true, tiled);
        std::vector<int32_t> ids{2, 4, 5};
        DecoderOutput out = model.forward(Tensor::from_int_data({1, 3}, ids));
        out.cache.append_limit = 18;
        for (int t = 3; t < 18; ++t) {
            ids.push_back((3 * t + 1) % 13);
            out = model.forward(Tensor::from_int_data({1, 1}, {ids.back()}), {}, {}, &out.cache);
            const DecoderOutput full = model.forward(Tensor::from_int_data({1, t + 1}, ids), {}, {}, nullptr,
                                                     false, DecoderLogits::Last);
            compare(out.logits.data(), full.logits.data(), "Cached and full decoder logits differ");
            check(out.cache.length == t + 1, "Physical capacity leaked into logical length");
        }
        GenerationOptions options;
        options.max_context = 64;
        options.max_new_tokens = 6;
        const std::vector<int32_t> reference = generate(model, {2, 4, 5, 1, 2}, options).ids;
        options.prefill_chunk_size = 2;
        check(generate(model, {2, 4, 5, 1, 2}, options).ids == reference, "Chunked prefill changed generation");
    }
}

void unary_contracts(Backend backend) {
    struct Contract {
        const char* imported;
        const char* native;
    };
    static constexpr Contract ops[] = {
#define ELMAN_POINTWISE(label, name) {#label, #name},
#define ELMAN_COMPOSITE(label, name) ELMAN_POINTWISE(label, name)
#include "Kernals/UnaryOperations.inc"
#undef ELMAN_COMPOSITE
#undef ELMAN_POINTWISE
    };
    for (const Contract& op : ops) {
        const Json config(Json::Object{});
        nn::validate_operation(op.native, config, 1, 1);
        const Json definition = Json::parse(std::string(R"({"inputs":{"x":{}},"outputs":{"y":{}},"nodes":[{"op":")") +
            op.imported + R"(","inputs":["x"],"output":"y"}]})");
        const InferenceSession session = make_graph_session(definition, {}, backend, current_device(backend));
        for (DType type : {DType::Float32, DType::Float16, DType::BFloat16}) {
            Tensor x = Tensor::from_data({2}, {.5f, 1.5f}, backend, true, type);
            const Tensor native = nn::execute_operation(op.native, {x}, config, backend, 1, true).at(0);
            sum_all(native).backward();
            const std::vector<float> gradient = x.grad();
            check(gradient.size() == 2, op.native);
            x.zero_grad();
            const Tensor imported = session.run_with_grad({{"x", x}}).at("y");
            check(imported.dtype() == native.dtype() && imported.shape() == native.shape(), op.native);
            sum_all(imported).backward();
            compare(imported.data(), native.data(), op.native);
            compare(x.grad(), gradient, op.native);
        }
    }
}

void graph_format(Backend backend, const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    Tensor x = Tensor::ones({2}, backend, true);
    Json::Object trace = Json::parse(sum_all(x).graph_json()).object();
    check(trace.at("format").string() == "elman.graph.trace", "Ambiguous trace format");
    for (const char* format : {"elman.graph.trace", "elman.graph"}) {
        const std::filesystem::path path = dir / "trace.json";
        trace["format"] = format;
        Json(trace).write(path.string());
        bool rejected = false;
        try {
            load_graph_session(path, backend, x.device());
        } catch (const std::invalid_argument& e) {
            rejected = std::string(e.what()).find("autograd trace") != std::string::npos;
        }
        check(rejected, "Expected an explicit trace format diagnostic");
    }
    bool rejected = false;
    try {
        graph::check_gradient_path({x}, x.detach());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Detached branch escaped graph validation");
}

void policy(Backend backend) {
    const Json def = Json::parse(R"({"format":"elman.model","version":1,"name":"RL","architecture":"continuous_actor_critic","input_features":1,"actions":1,"hidden_features":1,"hidden_layers":1})");
    std::unique_ptr<Model> model = create_model(def, backend, 42);
    model->parameters()[0].value.assign({1});
    model->parameters()[2].value.assign({1, 1});
    const Tensor input = Tensor::from_data({1, 1}, {100}, backend, true);
    sum_all(model->forward(input, true)).backward();
    check(input.grad().at(0) == 2, "ELU inactive branch overflow");
    Optimizer optimizer(Json::parse(R"({"optimizer":"sgd","learning_rate":0.1})"), *model);
    rl::PpoStep step;
    step.observation = {0};
    step.action = {0};
    step.advantage = 1;
    step.old_log_probability = -100;
    const rl::PpoResult positive = rl::ppo_update(*model, optimizer, {step});
    check(near(positive.policy_loss, -1.2) && near(positive.gradient_norm, 0), "PPO positive plateau");
    step.advantage = 0;
    check(near(rl::ppo_update(*model, optimizer, {step}).policy_loss, 0), "PPO zero advantage");
    step.advantage = -1;
    step.old_log_probability = 100;
    check(near(rl::ppo_update(*model, optimizer, {step}).policy_loss, .8), "PPO negative plateau");
    step.advantage = -1;
    step.old_log_probability = -200;
    const rl::PpoResult negative_spike = rl::ppo_update(*model, optimizer, {step});
    check(std::isfinite(negative_spike.policy_loss) && std::isfinite(negative_spike.gradient_norm),
          "PPO negative advantage log-ratio overflowed Float32");
}

void audit_regressions(Backend backend) {
    // 1. top_k=1 tie-breaking must match greedy_token (lowest token ID on ties),
    // and tiny finite temperatures must sample without overflowing to NaN.
    const Tensor tied_logits = Tensor::from_data({1, 4}, {2.0f, 5.0f, 5.0f, 5.0f}, backend);
    const Tensor empty_history = Tensor::zeros({1, 0}, backend, false, DType::Int32);
    SamplingOptions top1;
    top1.top_k = 1;
    top1.temperature = 1.0;
    SamplingRng rng_top1(99);
    check(sample_tokens(tied_logits, empty_history, top1, rng_top1).at(0) == greedy_token(tied_logits),
          "top_k=1 tie-breaking diverged from greedy_token");
    SamplingOptions tiny_temp;
    tiny_temp.temperature = 1e-38;
    SamplingRng rng_tiny(7);
    const int32_t sampled_tiny = sample_tokens(tied_logits, empty_history, tiny_temp, rng_tiny).at(0);
    check(sampled_tiny >= 1 && sampled_tiny <= 3,
          "Tiny temperature sampling failed or overflowed to NaN");

    // 2. soft_target_cross_entropy with zero target probability on -Inf / masked logits.
    const Tensor masked_logits = Tensor::from_data(
        {1, 3}, {1.0f, 2.0f, -std::numeric_limits<float>::infinity()}, backend, true);
    const Tensor target_probs = Tensor::from_data({1, 3}, {0.25f, 0.75f, 0.0f}, backend);
    Tensor soft_loss = soft_target_cross_entropy(masked_logits, target_probs);
    check(std::isfinite(soft_loss.data().at(0)),
          "soft_target_cross_entropy produced NaN on zero-probability masked class");
    soft_loss.backward();
    for (float g : masked_logits.grad()) {
        check(std::isfinite(g), "soft_target_cross_entropy backward produced non-finite gradient");
    }

    // 3. layer_norm on large constant rows near Float32 limits must remain centered and finite.
    const Tensor extreme = Tensor::from_data({1, 4}, {1.7e38f, 1.7e38f, 1.7e38f, 1.7e38f}, backend, true);
    const Tensor gamma = Tensor::ones({4}, backend, true);
    const Tensor beta = Tensor::zeros({4}, backend, true);
    Tensor normed = layer_norm(extreme, gamma, beta, 1e-5);
    for (float v : normed.data()) {
        check(std::isfinite(v) && std::abs(v) <= 1e-5f, "layer_norm overflowed on extreme finite inputs");
    }

    // 4. Tensor::zeros and Tensor::ones across integer dtypes.
    for (DType dt : {DType::Int8, DType::UInt8, DType::Int16, DType::Int32, DType::Int64}) {
        const Tensor z = Tensor::zeros({2, 3}, backend, false, dt);
        const Tensor o = Tensor::ones({2, 3}, backend, false, dt);
        check(z.dtype() == dt && o.dtype() == dt &&
              cast(z, DType::Int64).int64_data() == std::vector<int64_t>(6, 0) &&
              cast(o, DType::Int64).int64_data() == std::vector<int64_t>(6, 1),
              "Integer Tensor::zeros/ones contract failed");
    }

    // 5. BatchNorm2d eval() preserves narrow input dtype and protects running stats from NaN batches.
    nn::BatchNorm2d bn(2, backend);
    const Tensor clean_batch = Tensor::from_data({2, 2, 1, 1}, {1.0f, 2.0f, 3.0f, 4.0f}, backend, false, DType::Float16);
    bn.train(true);
    const Tensor train_out = bn(clean_batch);
    const std::vector<float> saved_mean = bn.named_buffers()[0].value.data();
    const std::vector<float> saved_var = bn.named_buffers()[1].value.data();
    const Tensor nan_batch = Tensor::from_data(
        {2, 2, 1, 1}, {std::numeric_limits<float>::quiet_NaN(), 1.0f, 2.0f, 3.0f}, backend);
    bn(nan_batch);
    check(bn.named_buffers()[0].value.data() == saved_mean && bn.named_buffers()[1].value.data() == saved_var,
          "Non-finite training batch corrupted BatchNorm2d running statistics");
    bn.train(false);
    const Tensor eval_out = bn(clean_batch);
    check(eval_out.dtype() == train_out.dtype(), "BatchNorm2d eval() changed narrow output dtype");
}

void random_streams(Backend backend, const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    check(operation_seed(training_seed(1337, 4), 6) != operation_seed(training_seed(1337, 0), 130),
          "NanoGPT cross-layer dropout seed collision");
    check(operation_seed(training_seed(42, 2), 6) != operation_seed(training_seed(42, 0), 68),
          "GPT2 cross-layer dropout seed collision");
    std::ofstream(dir / "drop.graph") << R"(
function main(x : Tensor([64])) -> (loss : Tensor([]))
{
    y = Dropout(x, probability = 0.5);
    return sum_all(y);
}
)";
    Json::Object config = Json::parse(R"({
      "format":"elman.training_graph","version":1,"model":"drop.graph",
      "inputs":{"x":{"tensor":"x"}},
      "training":{"steps":12,"learning_rate":0.1,"optimizer":"sgd","clip_grad_norm":0,"evaluation_batches":1,"log_every":12,"seed":42},
      "output":{"metrics":"metrics.json","tensors":[{"file":"drop.npy","values":{"x":"x"}}]}
    })").object();
    config["tensors"] = Json::Object{{"x", Json::Object{{"shape",Json::Array{64}},
        {"data",Json::Array(64, Json(1.))},{"trainable",true}}}};
    Json(std::move(config)).write((dir / "job.json").string());
    RunOptions options;
    options.backend = backend_name(backend);
    std::vector<float> previous;
    for (int replay = 0; replay < 2; ++replay) {
        train_graph(dir / "job.json", options);
        const std::vector<float> weights = load_tensor_archive(dir / "drop.npy", Backend::CPU).at("input").data();
        check(std::any_of(weights.begin(), weights.end(), [](float w) { return w > -1.3f && w < .9f; }),
              "Dropout mask never changed");
        check(!replay || weights == previous, "Seeded run did not replay");
        previous = weights;
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 3, "Expected backend and artifact directory");
        const Backend backend = parse_backend(argv[1]);
        if (!backend_available(backend)) {
            return 77;
        }
        gradients(backend);
        mixed_precision(backend);
        inference(backend);
        policy(backend);
        dense_cache(backend);
        decoder_cache(backend, std::filesystem::u8path(argv[2]) / "qwen");
        graph_format(backend, std::filesystem::u8path(argv[2]));
        decode_projections(backend);
        expert_dispatch(backend);
        unary_contracts(backend);
        dispatch_contracts(backend);
        activation_and_product_limits(backend);
        routing_limits(backend);
        attention_limits(backend);
        masked_attention_gradients(backend);
        shared_attention_heads(backend);
        causal_tiles(backend);
        attention_tiles(backend);
        audit_regressions(backend);
        random_streams(backend, std::filesystem::u8path(argv[2]));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
