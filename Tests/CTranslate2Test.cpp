#include "IO/CTranslate2.h"
#include "Models/Translation/Transformer.h"
#include <map>
#include "Core/TensorDispatch.h"
#include "Kernals/inference_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace elman;
namespace {
void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
template<class F> void rejects(F action) {
    bool rejected = false;
    try { action(); } catch (const std::exception&) { rejected = true; }
    check(rejected, "Malformed container was accepted");
}
void integer(std::ostream& out, uint64_t value, int width) {
    for (int i = 0; i < width; ++i) out.put(char(value >> (8 * i)));
}
void name(std::ostream& out, const std::string& value) {
    integer(out, value.size() + 1, 2);
    out.write(value.c_str(), value.size() + 1);
}
void tensor(std::ostream& out, const std::string& key, int type, const Tensor& value) {
    name(out, key);
    integer(out, value.shape().size(), 1);
    for (int dimension : value.shape()) integer(out, dimension, 4);
    integer(out, type, 1);
    const auto bytes = value.raw_data();
    integer(out, bytes.size(), 4);
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}
void fixture(const std::filesystem::path& path, bool cycle = false) {
    std::ofstream out(path, std::ios::binary);
    integer(out, 6, 4);
    name(out, "WhisperSpec");
    integer(out, 3, 4);
    integer(out, 4, 4);
    tensor(out, "weight", 1, cast(Tensor::from_int_data({2, 3}, {2, -4, 6, 12, -16, 20}), DType::Int8));
    tensor(out, "weight_scale", 0, Tensor::from_data({2}, {2, 4}));
    tensor(out, "bias", 4, Tensor::from_data({2}, {.25f, -.5f}, Backend::CPU, false, DType::Float16));
    tensor(out, "heads", 2, cast(Tensor::from_int_data({}, {20}), DType::Int16));
    integer(out, 2, 4);
    name(out, "tied"); name(out, cycle ? "chained" : "bias");
    name(out, "chained"); name(out, "tied");
    check(bool(out), "Could not write fixture");
}
void near(const Tensor& value, const std::vector<float>& expected) {
    const auto actual = cast(value, DType::Float32).data();
    check(actual.size() == expected.size(), "Unexpected tensor size");
    for (size_t i = 0; i < actual.size(); ++i)
        check(std::abs(actual[i] - expected[i]) < 1e-5, "Unexpected tensor value");
}
void translation_norm_parity(Backend backend) {
    const float epsilon = 1e-5f;
    int epsilon_bits;
    std::memcpy(&epsilon_bits, &epsilon, sizeof(epsilon_bits));
    for (const auto& shape : {Shape{1, 128}, Shape{1, 512}, Shape{11, 512},
                              Shape{11, 768}, Shape{11, 1024}, Shape{23, 1024}, Shape{23, 2048}}) {
        const int width = shape.back();
        std::vector<float> source(size_t(shape[0]) * width), scale(width), offset(width);
        for (size_t i = 0; i < source.size(); ++i)
            source[i] = float(int(i * 37 % 257) - 128) / 17.f;
        for (int i = 0; i < width; ++i) {
            scale[i] = 1.f + float(int(i * 13 % 31) - 15) / 100.f;
            offset[i] = float(int(i * 19 % 43) - 21) / 100.f;
        }
        const Tensor input = Tensor::from_data(shape, source, backend, false, DType::Float16);
        const Tensor weight = Tensor::from_data({width}, scale, backend, false, DType::Float16);
        const Tensor bias = Tensor::from_data({width}, offset, backend, false, DType::Float16);
        const Tensor expected = layer_norm(input, weight, bias, epsilon);
        const Tensor actual = dispatch_tensor("translation_layer_norm", shape, {input, weight, bias},
                                              {epsilon_bits}, DType::Float16);
        if (backend == Backend::CUDA)
            check(expected.raw_data() == actual.raw_data(), "Translation norm differs at FP16 bit level");
        else {
            const auto reference = expected.data(), result = actual.data();
            check(reference.size() == result.size(), "Translation norm output size changed");
            for (size_t i = 0; i < reference.size(); ++i)
                check(std::abs(reference[i] - result[i]) <= 0.015f,
                      "Translation norm differs from the generic Metal operator");
        }
    }
}
void translation_beam_scores(const std::filesystem::path& directory, Backend backend) {
    // A one-layer, width-one model exercises the public candidate selection
    // path, including CPU scoring, without depending on pretrained weights.
    constexpr int vocabulary = 513;
    const Tensor zero = Tensor::zeros({}), one = Tensor::ones({});
    std::map<std::string, Tensor> weights;
    for (const std::string side : {"encoder/", "decoder/"}) {
        weights[side + "num_heads"] = weights[side + "scale_embeddings"] = one;
        weights[side + "pre_norm"] = weights[side + "activation"] = zero;
        weights[side + "position_encodings/encodings"] = Tensor::zeros({1, 1});
        const std::string layer = side + "layer_0/";
        for (const std::string op : {"self_attention/", "ffn/", "attention/"}) {
            if (op == "attention/" && side == "encoder/") {
                continue;
            }
            const std::string prefix = layer + op;
            weights[prefix + "layer_norm/gamma"] = Tensor::ones({1});
            weights[prefix + "layer_norm/beta"] = Tensor::zeros({1});
            weights[prefix + "linear_0/weight"] = Tensor::zeros({op == "self_attention/" ? 3 : 1, 1});
            weights[prefix + "linear_1/weight"] = Tensor::zeros({op == "attention/" ? 2 : 1, 1});
        }
    }
    weights["encoder/multi_query_attention"] = weights["decoder/alibi"] = zero;
    weights["decoder/start_from_zero_embedding"] = zero;
    weights["decoder/layer_0/attention/linear_2/weight"] = Tensor::zeros({1, 1});
    weights["decoder/embeddings/weight"] = Tensor::zeros({vocabulary, 1});
    std::ofstream out(directory / "model.bin", std::ios::binary);
    integer(out, 6, 4);
    name(out, "TransformerSpec");
    integer(out, 7, 4);
    integer(out, weights.size(), 4);
    for (const std::pair<const std::string, Tensor>& item : weights) {
        tensor(out, item.first, 0, item.second);
    }
    integer(out, 0, 4);
    out.close();
    check(bool(out), "Could not write translation model");

    TranslationTransformer model(directory, backend, DType::Float32);
    std::vector<float> scores(3 * vocabulary, 1e20f);
    std::fill_n(scores.begin() + vocabulary, vocabulary, -1e20f);
    std::fill_n(scores.begin() + 2 * vocabulary, vocabulary, 0.f);
    for (int id : {2, 32, 256, 512}) {
        scores[2 * vocabulary + id] = 1e8f;
    }
    const TranslationCandidates candidates = model.select_candidates(Tensor::from_data({3, vocabulary}, scores, backend), 4);
    check(candidates.log_probabilities.size() == 12, "Missing translation candidates");
    for (int i = 0; i < 12; ++i) {
        const double expected = -std::log(i < 8 ? double(vocabulary) : 4.);
        check(std::abs(candidates.log_probabilities[i] - expected) < 2e-5, "Beam score lost its log normalizer");
    }
    check(candidates.ids == std::vector<int32_t>{0, 1, 2, 3, 0, 1, 2, 3, 2, 32, 256, 512}, "Unstable beam ties");
}

void translation_candidates_parity(Backend backend) {
    constexpr int batch = 2, vocabulary = 32, count = 4;
    std::vector<float> scores(batch * vocabulary);
    for (size_t i = 0; i < scores.size(); ++i)
        scores[i] = float(int(i * 17 % 31) - 15) * .11f;
    const Tensor logits = Tensor::from_data({batch, vocabulary}, scores, backend);
    const auto packed = dispatch_tensor("translation_beam_topk", {batch, count, 2}, {logits},
                                        {count}, DType::Float32).data();
    check(packed.size() == size_t(batch * count * 2), "Translation candidates have invalid shape");
    for (int row = 0; row < batch; ++row) {
        const auto first = scores.begin() + row * vocabulary;
        const double maximum = *std::max_element(first, first + vocabulary);
        double sum = 0;
        for (int i = 0; i < vocabulary; ++i) sum += std::exp(double(first[i]) - maximum);
        const double normalizer = maximum + std::log(sum);
        std::vector<int> order(vocabulary);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + count, order.end(),
                          [&](int left, int right) {
                              return first[left] > first[right] ||
                                     (first[left] == first[right] && left < right);
                          });
        for (int i = 0; i < count; ++i) {
            const size_t offset = size_t(row * count + i) * 2;
            check(packed[offset + 1] == float(order[i]), "Translation candidate ID changed");
            check(std::abs(double(packed[offset]) - (first[order[i]] - normalizer)) < 1e-3,
                  "Translation candidate log probability changed");
        }
    }
}
void translation_attention_parity(Backend backend) {
    constexpr int batch = 2, heads = 4, queries = 3, keys = 7, width = 64;
    std::vector<float> q(batch * heads * queries * width);
    std::vector<float> k(batch * heads * keys * width);
    std::vector<float> v(batch * heads * keys * width);
    std::vector<float> mask(batch * keys, 0.f);
    for (size_t i = 0; i < q.size(); ++i) q[i] = float(int(i * 19 % 101) - 50) / 61.f;
    for (size_t i = 0; i < k.size(); ++i) k[i] = float(int(i * 13 % 97) - 48) / 59.f;
    for (size_t i = 0; i < v.size(); ++i) v[i] = float(int(i * 23 % 103) - 51) / 67.f;
    mask[keys - 1] = mask[batch * keys - 1] = -1e9f;
    auto run = [&](DType dtype) {
        const Tensor query = Tensor::from_data({batch, heads, queries, width}, q, backend, false, dtype);
        const Tensor key = Tensor::from_data({batch, heads, keys, width}, k, backend, false, dtype);
        const Tensor value = Tensor::from_data({batch, heads, keys, width}, v, backend, false, dtype);
        const Tensor additive = Tensor::from_data({batch, 1, 1, keys}, mask, backend, false, dtype);
        return tiled_attention(query, key, value, additive, std::sqrt(width),
                               kAttentionQueryTile, true, keys - queries).data();
    };
    const auto expected = run(DType::Float32), actual = run(DType::Float16);
    check(expected.size() == actual.size(), "Translation attention output size changed");
    for (size_t i = 0; i < expected.size(); ++i)
        check(std::isfinite(actual[i]) && std::abs(expected[i] - actual[i]) < 0.03f,
              "Translation FP16 attention differs from FP32");
}
}

int main(int argc, char** argv) {
    try {
        check(argc == 3, "Usage: elman_ctranslate2_tests BACKEND DIRECTORY");
        const Backend backend = parse_backend(argv[1]);
        if (!backend_available(backend)) return 77;
        if (backend != Backend::CPU) {
            translation_norm_parity(backend);
            translation_candidates_parity(backend);
            translation_attention_parity(backend);
        }
        const auto directory = std::filesystem::u8path(argv[2]);
        std::filesystem::create_directories(directory);
        translation_beam_scores(directory, backend);
        const auto path = directory / "model.bin";
        fixture(path);
        const CTranslate2File file(path);
        check(file.specification() == "WhisperSpec" && file.revision() == 3, "Lost container metadata");
        check(file.tensors().size() == 6, "Lost aliases");
        check(file.info("chained").offset == file.info("bias").offset, "Alias payload was not shared");
        check(file.info("heads").shape.empty(), "Scalar shape was not preserved");
        near(file.load("heads", backend), {20});
        near(file.load_float("weight", backend, DType::Float32), {1, -2, 3, 3, -4, 5});
        near(file.load_float("chained", backend, DType::Float32), {.25f, -.5f});
        rejects([&] { file.load("absent", backend); });
        rejects([&] { file.load_float("weight", backend, DType::Int32); });
        rejects([&] { file.load_float("heads", backend, DType::Float32); });
        fixture(path, true);
        rejects([&] { CTranslate2File invalid(path); });
        fixture(path);
        {
            std::ofstream append(path, std::ios::binary | std::ios::app);
            append.put('!');
        }
        rejects([&] { CTranslate2File invalid(path); });
        fixture(path);
        std::filesystem::resize_file(path, std::filesystem::file_size(path) - 3);
        rejects([&] { CTranslate2File invalid(path); });
        fixture(path);
        {
            std::fstream change(path, std::ios::binary | std::ios::in | std::ios::out);
            integer(change, 7, 4);
        }
        rejects([&] { CTranslate2File invalid(path); });
        std::cout << "CTranslate2 container checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
