#include "Models/Translation/Transformer.h"
#include "Core/Device.h"
#include "IO/Json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
std::vector<int32_t> ids(const elman::Json& input) {
    std::vector<int32_t> result;
    for (const auto& value : input.array()) result.push_back(value.integer());
    return result;
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 4 && argc != 5)
            throw std::invalid_argument("Usage: elman_translation_probe MODEL cpu|cuda INPUT.json [float32]");
        const auto backend = elman::parse_backend(argv[2]);
        const auto input = elman::Json::read(argv[3]);
        const auto start = std::chrono::steady_clock::now();
        elman::TranslationTransformer model(argv[1], backend,
                                            argc == 5 ? elman::DType::Float32 : elman::DType::Float16);
        const auto loaded = std::chrono::steady_clock::now();
        const auto memory = model.encode(ids(input.at("source")));
        const auto encoded = std::chrono::steady_clock::now();
        const auto encoded_values = memory.encoded.data();
        const auto encoded_finite = std::count_if(encoded_values.begin(), encoded_values.end(),
                                                  [](float value) { return std::isfinite(value); });
        auto output = model.decode(ids(input.at("target")), memory);
        const auto decoded = std::chrono::steady_clock::now();
        const auto logits = output.logits.data();
        const auto logit_finite = std::count_if(logits.begin(), logits.end(),
                                                [](float value) { return std::isfinite(value); });
        std::vector<int> order(logits.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
        std::partial_sort(order.begin(), order.begin() + 8, order.end(),
                          [&](int left, int right) {
                              return std::isfinite(logits[left]) &&
                                     (!std::isfinite(logits[right]) || logits[left] > logits[right]);
                          });
        elman::Json::Array best;
        for (int i = 0; i < 8; ++i)
            best.emplace_back(elman::Json::Object{{"id", order[i]},
                                                   {"logit", std::isfinite(logits[order[i]])
                                                                 ? double(logits[order[i]]) : -1e30}});
        auto ms = [](auto from, auto to) {
            return std::chrono::duration<double, std::milli>(to - from).count();
        };
        elman::Json::Array generated;
        const int limit = input.int_or("max_tokens", 0);
        if (limit > 0) {
            auto cache = std::move(output.cache);
            for (int i = 0; i < limit; ++i) {
                const auto values = output.logits.data();
                const int next = int(std::max_element(values.begin(), values.end()) - values.begin());
                if (next == input.at("eos").integer()) break;
                generated.emplace_back(next);
                output = model.decode({next}, memory, &cache);
                cache = std::move(output.cache);
            }
        }
        const auto generated_end = std::chrono::steady_clock::now();
        elman::Json::Array repeats;
        for (int repetition = 0; repetition < input.int_or("repeat", 0); ++repetition) {
            const auto begin = std::chrono::steady_clock::now();
            const auto repeat_memory = model.encode(ids(input.at("source")));
            auto repeat_output = model.decode(ids(input.at("target")), repeat_memory);
            auto repeat_cache = std::move(repeat_output.cache);
            for (int i = 0; i < limit; ++i) {
                const auto values = repeat_output.logits.data();
                const int next = int(std::max_element(values.begin(), values.end()) - values.begin());
                if (next == input.at("eos").integer()) break;
                repeat_output = model.decode({next}, repeat_memory, &repeat_cache);
                repeat_cache = std::move(repeat_output.cache);
            }
            repeats.emplace_back(ms(begin, std::chrono::steady_clock::now()));
        }
        std::cout << elman::Json(elman::Json::Object{
            {"load_ms", ms(start, loaded)}, {"encode_ms", ms(loaded, encoded)},
            {"decode_ms", ms(encoded, decoded)}, {"top", best},
            {"generated", generated}, {"generate_ms", ms(encoded, generated_end)},
            {"full_ms", ms(loaded, generated_end)}, {"repeat_ms", repeats},
            {"encoded_finite", int(encoded_finite)}, {"encoded_total", int(encoded_values.size())},
            {"logit_finite", int(logit_finite)}, {"logit_total", int(logits.size())}}).dump(0) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
