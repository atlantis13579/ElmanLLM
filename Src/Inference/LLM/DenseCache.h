#pragma once

#include "Core/AxisCopy.h"
#include "Core/Device.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace elman::detail {
inline int cache_capacity(int stored, int used, int total, int limit) {
    if (used < 0 || total < used || stored < used ||
        (limit ? (limit < total || stored > limit) : stored != used)) {
        throw std::invalid_argument("Invalid dense cache extent");
    }
    if (!limit || stored >= total) {
        return total > stored ? total : stored;
    }
    return int(std::min<int64_t>(limit, std::max<int64_t>(total, int64_t(stored) * 2)));
}

// Existing tokens are immutable. Failed appends can leave data only after
// the caller's committed length, where the next attempt overwrites it.
inline Tensor append_cache(const Tensor& storage, const Tensor& values, int axis, int used, int limit) {
    if (axis < 0 || size_t(axis) >= values.shape().size() || storage.shape().size() != values.shape().size() ||
        storage.requires_grad() || values.requires_grad() || storage.dtype() != values.dtype() ||
        storage.backend() != values.backend() || storage.device() != values.device() ||
        used < 0 || values.shape()[axis] > std::numeric_limits<int>::max() - used) {
        throw std::invalid_argument("Invalid inference cache append");
    }
    const int stored = storage.shape()[axis];
    const int total = used + values.shape()[axis];
    const int capacity = cache_capacity(stored, used, total, limit);
    if (!limit) {
        return concat({storage, values}, axis);
    }
    DeviceScope owner(storage.backend(), storage.device());
    Tensor result = storage;
    if (capacity != stored) {
        Shape shape = storage.shape();
        shape[axis] = capacity;
        result = Tensor::zeros(shape, storage.backend(), false, storage.dtype());
        write_axis(result, storage, axis, 0);
    }
    write_axis(result, values, axis, used);
    return result;
}

inline Tensor latent_prefix(const Tensor& storage, int used) {
    const Shape& shape = storage.shape();
    if (shape.at(1) == used) {
        return storage;
    }
    if (shape.at(0) == 1) {
        return contiguous_view(storage, {1, used, shape.at(2)});
    }
    return slice(storage, 1, 0, used);
}
}  // namespace elman::detail
