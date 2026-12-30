#include "Models/Translation/Transformer.h"

#include "Core/Device.h"
#include "Core/Graph.h"
#include "Core/TensorDispatch.h"
#include "IO/CTranslate2.h"
#include "Kernals/inference_ops.h"
#include "Kernals/recurrent_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace elman {
namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::invalid_argument("TranslationTransformer: " + message);
}

// Call only after checking the host token or beam indices; the generic operation downloads CUDA indices again.
Tensor select_validated_rows(const Tensor& input, const Tensor& ids) {
    require(!input.shape().empty() && ids.shape().size() == 1,
            "invalid validated row selection");
    Shape shape = input.shape();
    shape[0] = int(ids.numel());
    return dispatch_tensor("index_select", shape, {input, ids}, {0}, input.dtype());
}

struct Norm {
    Tensor weight, bias;
    Tensor operator()(const Tensor& input) const {
        const int width = int(weight.numel());
        if (input.backend() != Backend::CPU && input.dtype() == DType::Float16 && !input.requires_grad() &&
            width >= 128 && width <= 8192 && width % 4 == 0) {
            const float epsilon = 1e-5f;
            int epsilon_bits;
            std::memcpy(&epsilon_bits, &epsilon, sizeof(epsilon));
            return dispatch_tensor("translation_layer_norm", input.shape(), {input, weight, bias},
                                   {epsilon_bits}, input.dtype());
        }
        return layer_norm(input, weight, bias, 1e-5);
    }
};

struct Linear {
    Tensor weight, bias;
    Tensor operator()(const Tensor& input) const { return linear(input, weight, bias); }
};

struct Block {
    Norm self_norm, cross_norm, ffn_norm;
    Linear self_qkv, self_out, cross_q, cross_kv, cross_out, ffn_in, ffn_out;
};

Tensor heads(const Tensor& value, int count) {
    const auto& shape = value.shape();
    return transpose(reshape(value, {shape[0], shape[1], count, shape[2] / count}), 1, 2);
}

Tensor attend(const Tensor& query, const TranslationAttention& memory, bool causal, int offset,
              const Tensor& mask = {}) {
    const auto& shape = query.shape();
    if (query.backend() != Backend::CPU && query.dtype() == DType::Float16) {
        const auto attention_mask = mask.defined() ? cast(mask, query.dtype())
                                                   : Tensor::zeros({}, query.backend(), false, query.dtype());
        const auto result = tiled_attention(query, memory.key, memory.value, attention_mask,
                                            std::sqrt(shape[3]), kAttentionQueryTile, causal, offset);
        return reshape(transpose(result, 1, 2), {shape[0], shape[2], shape[1] * shape[3]});
    }
    const auto q = cast(query, DType::Float32);
    const auto k = cast(memory.key, DType::Float32);
    const auto v = cast(memory.value, DType::Float32);
    auto result = tiled_attention(q, k, v, mask.defined() ? mask : Tensor::zeros({}, q.backend()),
                                  std::sqrt(shape[3]),
                                  kAttentionQueryTile, causal, offset);
    return cast(reshape(transpose(result, 1, 2), {shape[0], shape[2], shape[1] * shape[3]}), query.dtype());
}
} // namespace

struct TranslationTransformer::Impl {
    TranslationConfig config;
    Backend backend;
    DType dtype;
    int device;
    float embedding_scale = 1;
    bool swish = false;
    bool zero_decoder_start = false;
    Tensor embedding, source_embedding, output_projection, source_positions, target_positions, projection_bias;
    Norm source_final, target_final;
    std::vector<Block> encoder, decoder;

    Impl(const std::filesystem::path& directory, Backend target, DType precision)
        : backend(target), dtype(precision), device(current_device(target)) {
        require(is_compute_float(dtype), "weights require a floating compute dtype");
        const CTranslate2File file(directory / "model.bin");
        require(file.specification() == "TransformerSpec" && file.revision() == 7,
                "expected CTranslate2 TransformerSpec revision 7");
        auto integer = [&](const std::string& key) {
            return int(cast(file.load(key), DType::Float32).data()[0]);
        };
        auto floating = [&](const std::string& key) {
            return cast(file.load(key), DType::Float32).data()[0];
        };
        auto weight = [&](const std::string& key, const Shape& dimensions) {
            require(file.info(key).shape == dimensions, "invalid weight shape for " + key);
            return file.load_float(key, backend, dtype);
        };
        auto norm = [&](const std::string& prefix, int width) {
            return Norm{weight(prefix + "/gamma", {width}), weight(prefix + "/beta", {width})};
        };
        auto projection = [&](const std::string& prefix, int rows, int columns) {
            Linear result{weight(prefix + "/weight", {rows, columns}), {}};
            if (file.tensors().count(prefix + "/bias")) result.bias = weight(prefix + "/bias", {rows});
            return result;
        };
        auto& c = config;
        const auto& embedding_shape = file.info("decoder/embeddings/weight").shape;
        require(embedding_shape.size() == 2, "invalid token embedding");
        c.vocabulary = embedding_shape[0]; c.width = embedding_shape[1];
        c.encoder_heads = integer("encoder/num_heads");
        c.decoder_heads = integer("decoder/num_heads");
        c.pre_norm = integer("encoder/pre_norm") != 0;
        require((integer("decoder/pre_norm") != 0) == c.pre_norm, "encoder and decoder norm order differs");
        require(c.width > 0 && c.encoder_heads > 0 && c.decoder_heads > 0 &&
                    c.width % c.encoder_heads == 0 && c.width % c.decoder_heads == 0,
                "invalid attention dimensions");
        const int activation = integer("encoder/activation");
        require(activation == integer("decoder/activation") && (activation == 0 || activation == 2),
                "unsupported feed-forward activation");
        swish = activation == 2;
        embedding_scale = floating("encoder/scale_embeddings");
        require(std::abs(embedding_scale - floating("decoder/scale_embeddings")) < 1e-5f,
                "embedding scales differ");
        require(integer("encoder/multi_query_attention") == 0, "multi-query attention is unsupported");
        require(integer("decoder/alibi") == 0, "ALiBi is unsupported");
        zero_decoder_start = integer("decoder/start_from_zero_embedding") != 0;
        embedding = weight("decoder/embeddings/weight", embedding_shape);
        const std::string src_emb_key = file.tensors().count("encoder/embeddings_0/weight")
            ? "encoder/embeddings_0/weight"
            : (file.tensors().count("encoder/embeddings/weight") ? "encoder/embeddings/weight" : "");
        if (!src_emb_key.empty() && file.info(src_emb_key).offset != file.info("decoder/embeddings/weight").offset) {
            const Shape& src_emb_shape = file.info(src_emb_key).shape;
            require(src_emb_shape.size() == 2 && src_emb_shape[1] == c.width, "invalid source token embedding");
            c.source_vocabulary = src_emb_shape[0];
            source_embedding = weight(src_emb_key, src_emb_shape);
        } else {
            c.source_vocabulary = c.vocabulary;
            source_embedding = embedding;
        }
        if (file.tensors().count("decoder/projection/weight") &&
            file.info("decoder/projection/weight").offset != file.info("decoder/embeddings/weight").offset) {
            output_projection = weight("decoder/projection/weight", {c.vocabulary, c.width});
        } else {
            output_projection = embedding;
        }
        const auto& source_shape = file.info("encoder/position_encodings/encodings").shape;
        const auto& target_shape = file.info("decoder/position_encodings/encodings").shape;
        require(source_shape.size() == 2 && target_shape.size() == 2 &&
                    source_shape[1] == c.width && target_shape[1] == c.width,
                "invalid position encoding");
        c.source_positions = source_shape[0]; c.target_positions = target_shape[0];
        source_positions = weight("encoder/position_encodings/encodings", source_shape);
        target_positions = file.info("encoder/position_encodings/encodings").offset ==
                                   file.info("decoder/position_encodings/encodings").offset
                               ? source_positions : weight("decoder/position_encodings/encodings", target_shape);
        if (file.tensors().count("decoder/projection/bias"))
            projection_bias = weight("decoder/projection/bias", {c.vocabulary});
        if (c.pre_norm) {
            source_final = norm("encoder/layer_norm", c.width);
            target_final = norm("decoder/layer_norm", c.width);
        }
        auto load_blocks = [&](bool is_decoder, std::vector<Block>& blocks) {
            const std::string root = is_decoder ? "decoder" : "encoder";
            for (int i = 0;; ++i) {
                const std::string prefix = root + "/layer_" + std::to_string(i);
                if (!file.tensors().count(prefix + "/self_attention/linear_0/weight")) break;
                Block block;
                block.self_norm = norm(prefix + "/self_attention/layer_norm", c.width);
                block.self_qkv = projection(prefix + "/self_attention/linear_0", 3 * c.width, c.width);
                block.self_out = projection(prefix + "/self_attention/linear_1", c.width, c.width);
                block.ffn_norm = norm(prefix + "/ffn/layer_norm", c.width);
                const int expanded = file.info(prefix + "/ffn/linear_0/weight").shape[0];
                block.ffn_in = projection(prefix + "/ffn/linear_0", expanded, c.width);
                block.ffn_out = projection(prefix + "/ffn/linear_1", c.width, expanded);
                if (is_decoder) {
                    block.cross_norm = norm(prefix + "/attention/layer_norm", c.width);
                    block.cross_q = projection(prefix + "/attention/linear_0", c.width, c.width);
                    block.cross_kv = projection(prefix + "/attention/linear_1", 2 * c.width, c.width);
                    block.cross_out = projection(prefix + "/attention/linear_2", c.width, c.width);
                }
                blocks.push_back(std::move(block));
            }
        };
        load_blocks(false, encoder); load_blocks(true, decoder);
        c.encoder_layers = int(encoder.size()); c.decoder_layers = int(decoder.size());
        require(c.encoder_layers > 0 && c.decoder_layers > 0, "no Transformer layers were loaded");
    }

    Tensor activation(const Tensor& value) const {
        return swish ? mul(value, sigmoid(value)) : maximum(value, Tensor::zeros({}, value.backend()));
    }
    Tensor residual_norm(const Tensor& input, const Tensor& value, const Norm& norm) const {
        auto result = add(input, value);
        return config.pre_norm ? result : norm(result);
    }
    Tensor norm_input(const Tensor& input, const Norm& norm) const {
        return config.pre_norm ? norm(input) : input;
    }
    Tensor self_attention(const Tensor& input, const Block& block, int head_count,
                          const TranslationAttention* past, TranslationAttention& next, bool causal, int offset,
                          const Tensor& mask = {}) const {
        const int width = config.width;
        const Tensor mixed = block.self_qkv(norm_input(input, block.self_norm));
        const Tensor query = heads(slice(mixed, 2, 0, width), head_count);
        next.key = heads(slice(mixed, 2, width, 2 * width), head_count);
        next.value = heads(slice(mixed, 2, 2 * width, 3 * width), head_count);
        if (past) {
            next.key = concat({past->key, next.key}, 2);
            next.value = concat({past->value, next.value}, 2);
        }
        return residual_norm(input, block.self_out(attend(query, next, causal, offset, mask)),
                             block.self_norm);
    }
};

TranslationTransformer::TranslationTransformer(const std::filesystem::path& directory, Backend backend, DType dtype)
    : impl_(std::make_unique<Impl>(directory, backend, dtype)) {}
TranslationTransformer::~TranslationTransformer() = default;
const TranslationConfig& TranslationTransformer::config() const { return impl_->config; }

TranslationMemory TranslationTransformer::encode(const std::vector<int32_t>& tokens) const {
    const TranslationConfig& c = config();
    require(!tokens.empty() && tokens.size() <= size_t(c.source_positions), "source exceeds position limit");
    const int src_vocab = c.source_vocabulary > 0 ? c.source_vocabulary : c.vocabulary;
    for (int32_t token : tokens) {
        require(token >= 0 && token < src_vocab, "source token outside vocabulary");
    }
    DeviceScope owner(impl_->backend, impl_->device);
    graph::RecordingGuard no_grad;
    const int count = int(tokens.size());
    const Tensor ids = Tensor::from_int_data({count}, tokens, impl_->backend);
    Tensor value = reshape(select_validated_rows(impl_->source_embedding, ids), {1, count, c.width});
    value = add(mul(value, impl_->embedding_scale), slice(impl_->source_positions, 0, 0, count));
    for (const auto& block : impl_->encoder) {
        TranslationAttention attention;
        value = impl_->self_attention(value, block, c.encoder_heads, nullptr, attention, false, 0);
        const auto input = impl_->norm_input(value, block.ffn_norm);
        value = impl_->residual_norm(value, block.ffn_out(impl_->activation(block.ffn_in(input))), block.ffn_norm);
    }
    if (c.pre_norm) value = impl_->source_final(value);
    TranslationMemory memory;
    memory.encoded = value;
    for (const auto& block : impl_->decoder) {
        const auto mixed = block.cross_kv(value);
        memory.cross.push_back({heads(slice(mixed, 2, 0, c.width), c.decoder_heads),
                                heads(slice(mixed, 2, c.width, 2 * c.width), c.decoder_heads)});
    }
    return memory;
}

TranslationMemory TranslationTransformer::encode_batch(const std::vector<std::vector<int32_t>>& sources) const {
    const TranslationConfig& c = config();
    require(!sources.empty(), "source batch is empty");
    const int src_vocab = c.source_vocabulary > 0 ? c.source_vocabulary : c.vocabulary;
    int length = 0;
    for (const std::vector<int32_t>& source : sources) {
        require(!source.empty() && source.size() <= size_t(c.source_positions), "source exceeds position limit");
        length = std::max(length, int(source.size()));
        for (int32_t token : source) {
            require(token >= 0 && token < src_vocab, "source token outside vocabulary");
        }
    }
    const int batch = int(sources.size());
    const bool use_fp16_mask = impl_->backend != Backend::CPU && impl_->dtype == DType::Float16;
    const float pad_penalty = use_fp16_mask ? -65504.0f : -1e9f;
    std::vector<int32_t> tokens(size_t(batch) * length, 0);
    std::vector<float> mask(size_t(batch) * length, 0.0f);
    for (int row = 0; row < batch; ++row) {
        std::copy(sources[row].begin(), sources[row].end(), tokens.begin() + size_t(row) * length);
        std::fill(mask.begin() + size_t(row) * length + sources[row].size(),
                  mask.begin() + size_t(row + 1) * length, pad_penalty);
    }
    DeviceScope owner(impl_->backend, impl_->device);
    graph::RecordingGuard no_grad;
    const Tensor ids = Tensor::from_int_data({batch * length}, tokens, impl_->backend);
    TranslationMemory memory;
    memory.mask = Tensor::from_data({batch, 1, 1, length}, mask, impl_->backend, false,
                                    use_fp16_mask ? DType::Float16 : DType::Float32);
    Tensor value = reshape(select_validated_rows(impl_->source_embedding, ids), {batch, length, c.width});
    value = add(mul(value, impl_->embedding_scale), slice(impl_->source_positions, 0, 0, length));
    for (const auto& block : impl_->encoder) {
        TranslationAttention attention;
        value = impl_->self_attention(value, block, c.encoder_heads, nullptr, attention, false, 0, memory.mask);
        const auto input = impl_->norm_input(value, block.ffn_norm);
        value = impl_->residual_norm(value, block.ffn_out(impl_->activation(block.ffn_in(input))), block.ffn_norm);
    }
    if (c.pre_norm) value = impl_->source_final(value);
    memory.encoded = value;
    memory.cross.reserve(impl_->decoder.size());
    for (const auto& block : impl_->decoder) {
        const auto mixed = block.cross_kv(value);
        memory.cross.push_back({heads(slice(mixed, 2, 0, c.width), c.decoder_heads),
                                heads(slice(mixed, 2, c.width, 2 * c.width), c.decoder_heads)});
    }
    return memory;
}

TranslationMemory TranslationTransformer::expand_memory(const TranslationMemory& memory, int batch) const {
    require(batch > 0 && memory.cross.size() == size_t(config().decoder_layers), "invalid beam expansion");
    if (batch == 1) return memory;
    DeviceScope owner(impl_->backend, impl_->device); graph::RecordingGuard no_grad;
    TranslationMemory expanded;
    expanded.encoded = memory.encoded;
    if (memory.mask.defined()) expanded.mask = repeat(memory.mask, {batch, 1, 1, 1});
    expanded.cross.reserve(memory.cross.size());
    for (const auto& layer : memory.cross) {
        require(layer.key.shape().size() == 4 && layer.key.shape()[0] == 1 &&
                    layer.value.shape().size() == 4 && layer.value.shape()[0] == 1,
                "cross-attention memory must contain one source");
        expanded.cross.push_back({repeat(layer.key, {batch, 1, 1, 1}),
                                  repeat(layer.value, {batch, 1, 1, 1})});
    }
    return expanded;
}

TranslationMemory TranslationTransformer::select_memory(const TranslationMemory& memory,
                                                          const std::vector<int32_t>& indices) const {
    require(!indices.empty() && memory.cross.size() == size_t(config().decoder_layers),
            "invalid source memory selection");
    const int batch = memory.cross.front().key.shape()[0];
    for (int32_t index : indices) require(index >= 0 && index < batch, "source index outside memory");
    bool identity = size_t(batch) == indices.size();
    for (size_t i = 0; identity && i < indices.size(); ++i) identity = indices[i] == int32_t(i);
    if (identity) return memory;
    DeviceScope owner(impl_->backend, impl_->device); graph::RecordingGuard no_grad;
    const auto ids = Tensor::from_int_data({int(indices.size())}, indices, impl_->backend);
    TranslationMemory selected;
    selected.encoded = select_validated_rows(memory.encoded, ids);
    if (memory.mask.defined()) selected.mask = select_validated_rows(memory.mask, ids);
    selected.cross.reserve(memory.cross.size());
    for (const auto& layer : memory.cross)
        selected.cross.push_back({select_validated_rows(layer.key, ids), select_validated_rows(layer.value, ids)});
    return selected;
}

TranslationOutput TranslationTransformer::decode(const std::vector<int32_t>& tokens,
                                                    const TranslationMemory& memory,
                                                    const TranslationCache* past) const {
    const auto& c = config();
    const int offset = past ? past->length : 0;
    require(!tokens.empty() && offset >= 0 && tokens.size() <= size_t(c.target_positions - offset),
            "target exceeds position limit");
    require(memory.cross.size() == size_t(c.decoder_layers) &&
                (!past || past->self.size() == size_t(c.decoder_layers)), "invalid translation cache");
    for (int32_t token : tokens) require(token >= 0 && token < c.vocabulary, "target token outside vocabulary");
    DeviceScope owner(impl_->backend, impl_->device); graph::RecordingGuard no_grad;
    const int count = int(tokens.size());
    const auto ids = Tensor::from_int_data({count}, tokens, impl_->backend);
    auto value = reshape(select_validated_rows(impl_->embedding, ids), {1, count, c.width});
    if (impl_->zero_decoder_start && offset == 0) {
        value = count == 1 ? Tensor::zeros({1, 1, c.width}, impl_->backend, false, impl_->dtype)
                           : concat({Tensor::zeros({1, 1, c.width}, impl_->backend, false, impl_->dtype),
                                     slice(value, 1, 1, count)}, 1);
    }
    value = add(mul(value, impl_->embedding_scale), slice(impl_->target_positions, 0, offset, offset + count));
    TranslationOutput result;
    result.cache.length = offset + count;
    result.cache.self.resize(c.decoder_layers);
    for (int i = 0; i < c.decoder_layers; ++i) {
        const auto& block = impl_->decoder[i];
        value = impl_->self_attention(value, block, c.decoder_heads,
                                      past ? &past->self[i] : nullptr, result.cache.self[i], true, offset);
        const auto query = heads(block.cross_q(impl_->norm_input(value, block.cross_norm)), c.decoder_heads);
        const auto attended = attend(query, memory.cross[i], false, 0, memory.mask);
        value = impl_->residual_norm(value, block.cross_out(attended),
                                     block.cross_norm);
        const auto input = impl_->norm_input(value, block.ffn_norm);
        value = impl_->residual_norm(value, block.ffn_out(impl_->activation(block.ffn_in(input))), block.ffn_norm);
    }
    if (c.pre_norm) value = impl_->target_final(value);
    result.logits = cast(linear(slice(value, 1, count - 1, count), impl_->output_projection,
                                 impl_->projection_bias), DType::Float32);
    return result;
}

TranslationOutput TranslationTransformer::decode_prefix_batch(const std::vector<int32_t>& prefix,
                                                                 const TranslationMemory& memory) const {
    const auto& c = config();
    require(!prefix.empty() && prefix.size() <= size_t(c.target_positions) &&
                memory.cross.size() == size_t(c.decoder_layers), "invalid decoder prefix batch");
    const int batch = memory.cross.front().key.shape()[0], count = int(prefix.size());
    require(batch > 0, "decoder prefix batch is empty");
    for (int32_t token : prefix) require(token >= 0 && token < c.vocabulary, "target token outside vocabulary");
    std::vector<int32_t> tokens;
    tokens.reserve(size_t(batch) * count);
    for (int i = 0; i < batch; ++i) tokens.insert(tokens.end(), prefix.begin(), prefix.end());
    DeviceScope owner(impl_->backend, impl_->device); graph::RecordingGuard no_grad;
    const auto ids = Tensor::from_int_data({batch * count}, tokens, impl_->backend);
    auto value = reshape(select_validated_rows(impl_->embedding, ids), {batch, count, c.width});
    if (impl_->zero_decoder_start)
        value = count == 1 ? Tensor::zeros({batch, 1, c.width}, impl_->backend, false, impl_->dtype)
                           : concat({Tensor::zeros({batch, 1, c.width}, impl_->backend, false, impl_->dtype),
                                     slice(value, 1, 1, count)}, 1);
    value = add(mul(value, impl_->embedding_scale), slice(impl_->target_positions, 0, 0, count));
    TranslationOutput result;
    result.cache.length = count;
    result.cache.self.resize(c.decoder_layers);
    for (int i = 0; i < c.decoder_layers; ++i) {
        const auto& block = impl_->decoder[i];
        value = impl_->self_attention(value, block, c.decoder_heads, nullptr, result.cache.self[i], true, 0);
        const auto query = heads(block.cross_q(impl_->norm_input(value, block.cross_norm)), c.decoder_heads);
        const auto attended = attend(query, memory.cross[i], false, 0, memory.mask);
        value = impl_->residual_norm(value, block.cross_out(attended), block.cross_norm);
        const auto input = impl_->norm_input(value, block.ffn_norm);
        value = impl_->residual_norm(value, block.ffn_out(impl_->activation(block.ffn_in(input))), block.ffn_norm);
    }
    if (c.pre_norm) value = impl_->target_final(value);
    result.logits = reshape(cast(linear(slice(value, 1, count - 1, count), impl_->output_projection,
                                         impl_->projection_bias), DType::Float32), {batch, c.vocabulary});
    return result;
}

TranslationOutput TranslationTransformer::decode_batch(const std::vector<int32_t>& tokens,
                                                         const TranslationMemory& memory,
                                                         const TranslationCache& past) const {
    const auto& c = config();
    const int batch = int(tokens.size()), offset = past.length;
    require(batch > 0 && offset > 0 && offset < c.target_positions &&
                memory.cross.size() == size_t(c.decoder_layers) &&
                past.self.size() == size_t(c.decoder_layers), "invalid batched decoder state");
    for (int32_t token : tokens) require(token >= 0 && token < c.vocabulary, "target token outside vocabulary");
    for (int i = 0; i < c.decoder_layers; ++i)
        require(memory.cross[i].key.shape()[0] == batch && memory.cross[i].value.shape()[0] == batch &&
                    past.self[i].key.shape()[0] == batch && past.self[i].value.shape()[0] == batch,
                "batched decoder state has inconsistent beam counts");
    if (batch == 1) return decode(tokens, memory, &past);
    DeviceScope owner(impl_->backend, impl_->device); graph::RecordingGuard no_grad;
    const auto ids = Tensor::from_int_data({batch}, tokens, impl_->backend);
    auto value = reshape(select_validated_rows(impl_->embedding, ids), {batch, 1, c.width});
    value = add(mul(value, impl_->embedding_scale),
                slice(impl_->target_positions, 0, offset, offset + 1));
    TranslationOutput result;
    result.cache.length = offset + 1;
    result.cache.self.resize(c.decoder_layers);
    for (int i = 0; i < c.decoder_layers; ++i) {
        const auto& block = impl_->decoder[i];
        value = impl_->self_attention(value, block, c.decoder_heads,
                                      &past.self[i], result.cache.self[i], true, offset);
        const auto query = heads(block.cross_q(impl_->norm_input(value, block.cross_norm)), c.decoder_heads);
        const auto attended = attend(query, memory.cross[i], false, 0, memory.mask);
        value = impl_->residual_norm(value, block.cross_out(attended), block.cross_norm);
        const auto input = impl_->norm_input(value, block.ffn_norm);
        value = impl_->residual_norm(value, block.ffn_out(impl_->activation(block.ffn_in(input))), block.ffn_norm);
    }
    if (c.pre_norm) value = impl_->target_final(value);
    result.logits = reshape(cast(linear(value, impl_->output_projection, impl_->projection_bias), DType::Float32),
                            {batch, c.vocabulary});
    return result;
}

TranslationCache TranslationTransformer::select_cache(const TranslationCache& cache,
                                                        const std::vector<int32_t>& indices) const {
    require(!indices.empty() && cache.self.size() == size_t(config().decoder_layers),
            "invalid beam cache selection");
    const int batch = cache.self.front().key.shape()[0];
    for (int32_t index : indices) require(index >= 0 && index < batch, "beam index outside cache");
    bool identity = size_t(batch) == indices.size();
    for (size_t i = 0; identity && i < indices.size(); ++i) identity = indices[i] == int32_t(i);
    if (identity) return cache;
    DeviceScope owner(impl_->backend, impl_->device); graph::RecordingGuard no_grad;
    const auto ids = Tensor::from_int_data({int(indices.size())}, indices, impl_->backend);
    TranslationCache selected;
    selected.length = cache.length;
    selected.self.reserve(cache.self.size());
    for (const auto& layer : cache.self)
        selected.self.push_back({select_validated_rows(layer.key, ids), select_validated_rows(layer.value, ids)});
    return selected;
}

TranslationCandidates TranslationTransformer::select_candidates(const Tensor& logits, int count) const {
    const auto& shape = logits.shape();
    require(!shape.empty() && shape.back() == config().vocabulary && logits.dtype() == DType::Float32 &&
                logits.backend() == impl_->backend && count > 0 && count <= 9 && count <= config().vocabulary,
            "invalid translation candidate request");
    const int batch = int(logits.numel() / config().vocabulary);
    const auto matrix = reshape(logits, {batch, config().vocabulary});
    TranslationCandidates result;
    result.batch = batch;
    result.count = count;
    result.ids.reserve(size_t(batch) * count);
    result.log_probabilities.reserve(size_t(batch) * count);
    if (impl_->backend != Backend::CPU) {
        DeviceScope owner(impl_->backend, impl_->device); graph::RecordingGuard no_grad;
        const auto packed = dispatch_tensor("translation_beam_topk", {batch, count, 2}, {matrix},
                                             {count}, DType::Float32);
        const auto values = packed.data();
        for (int i = 0; i < batch * count; ++i) {
            const float score = values[size_t(i) * 2], id = values[size_t(i) * 2 + 1];
            require(std::isfinite(score) && std::isfinite(id) && id >= 0 && id < config().vocabulary &&
                        std::floor(id) == id, "translation candidate is not finite");
            result.ids.push_back(int32_t(id));
            result.log_probabilities.push_back(score);
        }
    } else {
        const auto values = matrix.data();
        for (int row = 0; row < batch; ++row) {
            const float* data = values.data() + size_t(row) * config().vocabulary;
            const float maximum = *std::max_element(data, data + config().vocabulary);
            require(std::isfinite(maximum), "translation logits are not finite");
            double sum = 0;
            for (int i = 0; i < config().vocabulary; ++i) {
                sum += std::exp(double(data[i]) - maximum);
            }
            require(std::isfinite(sum), "translation logits are not finite");
            const double log_sum = std::log(sum);
            std::vector<int32_t> order(config().vocabulary);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + count, order.end(),
                              [data](int32_t left, int32_t right) {
                                  return data[left] == data[right] ? left < right : data[left] > data[right];
                              });
            for (int i = 0; i < count; ++i) {
                require(std::isfinite(data[order[i]]), "translation candidate is not finite");
                result.ids.push_back(order[i]);
                result.log_probabilities.push_back((double(data[order[i]]) - maximum) - log_sum);
            }
        }
    }
    return result;
}

} // namespace elman
