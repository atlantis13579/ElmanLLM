#pragma once

#include "Core/tensor.h"
#include <filesystem>
#include <memory>
#include <vector>

namespace elman {

struct TranslationAttention {
    Tensor key, value;
};

struct TranslationMemory {
    Tensor encoded;
    std::vector<TranslationAttention> cross;
    Tensor mask;
};

struct TranslationCache {
    std::vector<TranslationAttention> self;
    int length = 0;
};

struct TranslationOutput {
    Tensor logits;
    TranslationCache cache;
};

struct TranslationCandidates {
    int batch = 0, count = 0;
    std::vector<int32_t> ids;
    std::vector<double> log_probabilities;
};

struct TranslationConfig {
    int width = 0, vocabulary = 0, source_vocabulary = 0, encoder_layers = 0, decoder_layers = 0;
    int encoder_heads = 0, decoder_heads = 0, source_positions = 0, target_positions = 0;
    bool pre_norm = false;
};

// Native encoder-decoder inference for CTranslate2 TransformerSpec revision 7.
class TranslationTransformer {
public:
    TranslationTransformer(const std::filesystem::path& directory, Backend backend, DType dtype = DType::Float16);
    ~TranslationTransformer();
    TranslationTransformer(const TranslationTransformer&) = delete;
    TranslationTransformer& operator=(const TranslationTransformer&) = delete;
    const TranslationConfig& config() const;
    TranslationMemory encode(const std::vector<int32_t>& tokens) const;
    TranslationMemory encode_batch(const std::vector<std::vector<int32_t>>& sources) const;
    TranslationMemory expand_memory(const TranslationMemory& memory, int batch) const;
    TranslationMemory select_memory(const TranslationMemory& memory, const std::vector<int32_t>& indices) const;
    TranslationOutput decode(const std::vector<int32_t>& tokens, const TranslationMemory& memory,
                             const TranslationCache* past = nullptr) const;
    TranslationOutput decode_prefix_batch(const std::vector<int32_t>& prefix,
                                           const TranslationMemory& memory) const;
    TranslationOutput decode_batch(const std::vector<int32_t>& tokens, const TranslationMemory& memory,
                                   const TranslationCache& past) const;
    TranslationCache select_cache(const TranslationCache& cache, const std::vector<int32_t>& indices) const;
    TranslationCandidates select_candidates(const Tensor& logits, int count) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace elman
