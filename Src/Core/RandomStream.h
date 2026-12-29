#pragma once

#include <cstdint>

namespace elman {

// A bijective 32-bit finalizer keeps adjacent logical counters far apart.
inline uint32_t mix_stream(uint32_t value) {
  value ^= value >> 16;
  value *= 0x7feb352du;
  value ^= value >> 15;
  value *= 0x846ca68bu;
  return value ^ (value >> 16);
}

inline uint32_t training_seed(uint32_t base, uint64_t attempt, uint32_t micro = 0,
                              uint32_t rank = 0) {
  const uint32_t stream = mix_stream(base ^ mix_stream(rank)) ^ mix_stream(micro + 0x9e3779b9u);
  const uint32_t epoch = mix_stream(stream ^ uint32_t(attempt >> 32));
  return mix_stream(epoch + uint32_t(attempt));
}

inline uint32_t operation_seed(uint32_t seed, uint32_t ordinal) {
  return mix_stream(seed ^ mix_stream(ordinal + 0x85ebca6bu));
}

}  // namespace elman
