#include "Inference/LLM/Experts.h"
#include "Core/Graph.h"
#include "Core/Memory.h"
#include "Core/TensorDispatch.h"
#include "Core/AxisCopy.h"
#include "Core/Device.h"
#include "Kernals/sort_params.h"
#include "Kernals/sdpa.h"
#include <climits>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace elman {
namespace {
void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(std::string("Expert routing: ") + message);
}

Tensor log_sigmoid(const Tensor& x) {
    if (x.backend() != Backend::Metal) {
        return dispatch_tensor("log_sigmoid", x.shape(), {x}, {});
    }
    const Tensor zero = Tensor::zeros({}, x.backend());
    const Tensor tail = exp(mul(abs(x), -1.));
    const Tensor correction = log(add(tail, 1.));
    return sub(minimum(x, zero), correction);
}

Tensor top_indices(const Tensor& scores, int k) {
    Shape shape = scores.shape();
    if (k == shape.back()) {
        return argsort(scores, -1, true);
    }
    if (scores.backend() == Backend::Metal ||
        (scores.backend() == Backend::CUDA && shape.back() > kernal_attr::sorting::kBlockWidth)) {
        return slice(argsort(scores, -1, true), -1, 0, k);
    }
    shape.back() = k;
    return dispatch_tensor("argsort", shape, {scores}, {int(shape.size()) - 1, 1, k}, DType::Int32);
}

std::pair<Tensor, Tensor> group_terms(const Tensor& candidates, const Tensor& constant,
                                      const Tensor& floor, bool logistic) {
    if (candidates.backend() != Backend::Metal) {
        const Shape shape{candidates.shape()[0], candidates.shape()[1]};
        const Tensor terms = dispatch_tensor("expert_pair", {2, shape[0], shape[1]}, {candidates, constant},
                                             {int(logistic)});
        return {contiguous_view(terms, shape), contiguous_view(terms, shape, terms.numel() / 2)};
    }
    // MPSGraph expresses the same reduction with tensor operations.
    const Tensor best = top_indices(candidates, 2);
    const Tensor pairs = dispatch_tensor("gather", best.shape(), {candidates, best}, {2});
    Tensor logs = pairs, direction, pair_sum;
    if (logistic || constant.defined()) {
        pair_sum = sum(pairs, -1);
    }
    if (logistic) {
        // Above a sum of one, compare the complementary probabilities in
        // reverse order. Two positive logits can both round to sigmoid == 1.
        // Opposite logits sum to exactly one in probability space. Give
        // all such pairs the same key before rounding can break the tie.
        const Tensor zero = Tensor::zeros({}, pairs.backend());
        const Tensor one = Tensor::ones({}, pairs.backend());
        direction = where(eq(pair_sum, zero), zero, where(gt(pair_sum, zero), mul(one, -1.), one));
        logs = log_sigmoid(mul(pairs, unsqueeze(direction, -1)));
    }
    Tensor peaks = amax(logs, -1);
    Tensor residual = amax(log_softmax(maximum(logs, floor), -1), -1);
    if (logistic) {
        peaks = mul(peaks, direction);
        residual = mul(residual, direction);
    }
    if (constant.defined()) {
        const Tensor zero = Tensor::zeros({}, pairs.backend());
        peaks = where(constant, peaks, pair_sum);
        residual = where(constant, residual, zero);
    }
    return {peaks, mul(residual, -1.)};
}

Tensor group_ranks(const Tensor& candidates, const Tensor& constant, const Tensor& floor,
                   const ExpertRoutingOptions& options) {
    if (options.group_score == ExpertGroupScore::Maximum) {
        return amax(candidates, -1);
    }
    const std::pair<Tensor, Tensor> terms = group_terms(candidates, constant, floor, options.score == ExpertScore::Sigmoid);
    const Tensor& peaks = terms.first;
    // Each log-sum differs from the pair maximum by at most log(2).
    // Center at the last selected peak so that this correction survives
    // even when other groups are billions of logit units away.
    Tensor cutoff;
    if (options.selected_groups == 1) {
        cutoff = amax(peaks, -1, true);
    } else {
        const Tensor high = top_indices(peaks, options.selected_groups);
        cutoff = amin(dispatch_tensor("gather", high.shape(), {peaks, high}, {1}), -1, true);
    }
    return add(sub(peaks, maximum(cutoff, floor)), terms.second);
}

} // namespace

void ExpertRoutingOptions::validate() const {
    require((score == ExpertScore::Softmax || score == ExpertScore::Sigmoid) &&
        (group_score == ExpertGroupScore::Maximum || group_score == ExpertGroupScore::TopTwo), "invalid scoring mode");
    require(experts > 0 && top_k > 0 && top_k <= experts, "invalid expert count or top-k");
    require(groups > 0 && experts % groups == 0 && selected_groups > 0 && selected_groups <= groups,
            "invalid expert groups");
    require(int64_t(selected_groups) * (experts / groups) >= top_k, "selected groups cannot supply top-k experts");
    require(group_score != ExpertGroupScore::TopTwo || experts / groups >= 2, "top-two groups require two experts");
    require(std::isfinite(scale) && scale > 0 && std::isfinite(normalization_epsilon) && normalization_epsilon >= 0,
            "invalid mixture scaling or normalization");
}

ExpertRoutes route_experts(const Tensor& logits, const ExpertRoutingOptions& options, const Tensor& correction_bias) {
    options.validate();
    require(logits.defined() && logits.shape().size() == 2 && logits.shape()[1] == options.experts,
            "logits must have shape [tokens, experts]");
    require(is_compute_float(logits.dtype()) && !logits.requires_grad(), "routing requires inference floating logits");
    DeviceScope owner(logits.backend(), logits.device());
    const int tokens = logits.shape()[0];
    graph::RecordingGuard inference;
    const Tensor wide = cast(logits, DType::Float32);
    const bool logistic = options.score == ExpertScore::Sigmoid;
    const bool grouped = options.selected_groups < options.groups;
    const bool corrected = correction_bias.defined();
    float epsilon = options.normalization_epsilon;
    // Unrestricted top-k includes the largest probability, so selected
    // mass is at least 1 / experts. If epsilon rounds away even there,
    // the global normalizer cancels and only selected logits are needed.
    if (options.normalize && !logistic && !grouped && !corrected &&
        double(epsilon) * options.experts < .25 * std::numeric_limits<float>::epsilon()) {
        epsilon = 0.f;
    }
    if (corrected) {
        require(correction_bias.shape() == Shape{options.experts} && correction_bias.backend() == logits.backend() &&
                correction_bias.device() == logits.device() && is_compute_float(correction_bias.dtype()) &&
                !correction_bias.requires_grad(), "invalid correction bias");
    }

    const bool need_scores = !options.normalize || (!logistic && !corrected && epsilon > 0);
    const bool selected_sigmoid = logistic && !corrected && options.normalize;
    const Tensor log_scores = logistic && !selected_sigmoid ? log_sigmoid(wide) : wide;
    Tensor scores, selection = wide, constant;
    if (corrected) {
        const Tensor bias = cast(correction_bias, DType::Float32);
        constant = eq(amax(bias, 0), amin(bias, 0));
        scores = logistic ? exp(log_scores) : masked_softmax(wide);
        // A constant offset cannot affect ranking, even in saturated tails.
        selection = where(constant, wide, add(scores, bias));
        if (!need_scores) {
            scores = {};
        }
    }
    if (grouped) {
        const int width = options.experts / options.groups;
        const Tensor floor = Tensor::from_data({}, {std::numeric_limits<float>::lowest()}, logits.backend());
        const Tensor candidates = reshape(selection, {tokens, options.groups, width});
        const Tensor chosen = top_indices(group_ranks(candidates, constant, floor, options),
                                          options.selected_groups);
        const Tensor empty = Tensor::zeros({tokens, options.groups}, logits.backend(), false, DType::Bool);
        const Tensor ones = Tensor::ones(chosen.shape(), logits.backend(), false, DType::Bool);
        const Tensor mask = dispatch_tensor("scatter", empty.shape(), {empty, chosen, ones}, {1}, DType::Bool);
        // Reserve -infinity for excluded groups even when a selected
        // group's remaining experts all have zero probability.
        const Tensor excluded = Tensor::from_data({}, {-std::numeric_limits<float>::infinity()}, logits.backend());
        selection = reshape(where(unsqueeze(mask, -1), maximum(candidates, floor), excluded), logits.shape());
    }
    const Tensor indices = top_indices(selection, options.top_k);
    // The indices come from a permutation of this axis. Correction bias
    // affects selection only and never enters the mixture weights.
    Tensor weights;
    if (need_scores) {
        if (!scores.defined()) {
            scores = logistic ? exp(log_scores) : masked_softmax(wide);
        }
        weights = dispatch_tensor("gather", indices.shape(), {scores, indices}, {1});
        if (options.normalize) {
            weights = div(weights, add(sum(weights, -1, true), epsilon));
        }
    } else {
        Tensor source = log_scores;
        if (!logistic && epsilon > 0) {
            const Tensor blocked = Tensor::from_data({}, {-std::numeric_limits<float>::infinity()}, wide.backend());
            source = where(eq(wide, blocked), blocked, log_softmax(wide, -1));
        }
        Tensor selected = dispatch_tensor("gather", indices.shape(), {source, indices}, {1});
        if (selected_sigmoid) {
            selected = log_sigmoid(selected);
        }
        if (epsilon > 0) {
            const Tensor extra = Tensor::from_data({tokens, 1}, std::vector<float>(tokens, std::log(epsilon)), logits.backend());
            selected = concat({selected, extra}, 1);
        }
        weights = epsilon > 0 ? softmax(selected, -1) : masked_softmax(selected);
        if (epsilon > 0) {
            weights = tokens == 1 ? contiguous_view(weights, indices.shape()) : slice(weights, 1, 0, options.top_k);
        }
    }
    if ((!options.normalize || options.scale_normalized) && options.scale != 1.f) {
        weights = mul(weights, options.scale);
    }
    return {indices, weights, options.experts};
}

Tensor evaluate_experts(const Tensor& input, const ExpertRoutes& routes,
                        const std::function<Tensor(int, const Tensor&)>& expert) {
    require(input.defined() && input.shape().size() == 2 && is_compute_float(input.dtype()) && !input.requires_grad(),
            "expert input must be an inference floating matrix");
    DeviceScope owner(input.backend(), input.device());
    require(bool(expert) && routes.experts > 0 && routes.indices.defined() && routes.weights.defined(), "missing routing data");
    require(routes.indices.shape().size() == 2 && routes.indices.shape()[0] == input.shape()[0] &&
            routes.indices.shape()[1] > 0 && routes.indices.shape()[1] <= routes.experts &&
            routes.weights.shape() == routes.indices.shape(), "route geometry differs");
    require(routes.indices.dtype() == DType::Int32 && routes.weights.dtype() == DType::Float32 &&
            routes.indices.backend() == input.backend() && routes.weights.backend() == input.backend() &&
            routes.indices.device() == input.device() && routes.weights.device() == input.device() &&
            !routes.weights.requires_grad(), "route backend or dtype differs");
    const int tokens = input.shape()[0], hidden = input.shape()[1], top_k = routes.indices.shape()[1];
    require(int64_t(tokens) * top_k <= INT_MAX && int64_t(tokens) * top_k * hidden <= INT_MAX,
            "expert output exceeds indexing limits");
    graph::RecordingGuard inference;
    // Arbitrary host callbacks still need the active IDs. Build a single
    // stable permutation and its inverse for the whole batch, then transfer
    // both together. No per-expert index transfers or validations.
    const int count = tokens * top_k;
    if (!count) {
        return Tensor::zeros(input.shape(), input.backend(), false, input.dtype());
    }
    require(count <= INT_MAX / 2, "route map exceeds indexing limits");
    MemoryReservation metadata(Backend::CPU, checked_memory_add(checked_memory_mul(count, sizeof(int32_t) * 3),
        checked_memory_mul(size_t(routes.experts) + 1, sizeof(int32_t) * 2)));
    const std::vector<int32_t> ids = routes.indices.int_data();
    std::vector<int32_t> end(routes.experts), seen(routes.experts, -1);
    for (int slot = 0; slot < count; ++slot) {
        const int id = ids[slot], token = slot / top_k;
        require(id >= 0 && id < routes.experts, "expert index is outside the configured range");
        require(seen[id] != token, "an expert occurs twice for one token");
        seen[id] = token;
        ++end[id];
    }
    int cursor = 0;
    for (int32_t& offset : end) {
        const int length = offset;
        offset = cursor;
        cursor += length;
    }
    std::vector<int32_t> mapping(2 * count);
    for (int slot = 0; slot < count; ++slot) {
        const int position = end[ids[slot]]++;
        mapping[position] = tokens == 1 ? slot : slot / top_k;
        mapping[count + slot] = position;
    }
    Tensor selected = input, inverse;
    if (tokens > 1) {
        const Tensor map = Tensor::from_int_data({2 * count}, mapping, input.backend());
        const Tensor rows = contiguous_view(map, {count});
        inverse = contiguous_view(map, {count}, count);
        selected = dispatch_tensor("index_select", {count, hidden}, {input, rows}, {0}, input.dtype());
    }
    Tensor output = Tensor::zeros({count, hidden}, input.backend(), false, input.dtype());
    int start = 0;
    for (int id = 0; id < routes.experts; ++id) {
        const int length = end[id] - start;
        if (!length) {
            continue;
        }
        Tensor rows = tokens == 1 ? input : contiguous_view(selected, {length, hidden}, size_t(start) * hidden);
        Tensor values = expert(id, rows);
        require(values.defined() && values.shape() == Shape{length, hidden} && values.backend() == input.backend() &&
                values.device() == input.device() && values.dtype() == input.dtype() && !values.requires_grad(),
                "expert returned an incompatible output");
        const int destination = tokens == 1 ? mapping[start] : start;
        detail::write_axis(output, values, 0, destination);
        start = end[id];
    }
    if (tokens > 1) {
        output = dispatch_tensor("index_select", {count, hidden}, {output, inverse}, {0}, input.dtype());
    }
    Tensor grouped = reshape(cast(output, DType::Float32), {tokens, top_k, hidden});
    return cast(sum(mul(grouped, unsqueeze(routes.weights, -1)), 1), input.dtype());
}
} // namespace elman
