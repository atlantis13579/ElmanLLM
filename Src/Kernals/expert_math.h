#pragma once
#include <cmath>

#ifdef __CUDACC__
#define ELMAN_EXPERT_HD __host__ __device__
#else
#define ELMAN_EXPERT_HD
#endif

namespace elman {
ELMAN_EXPERT_HD inline float expert_log_sigmoid(float x) {
    return fminf(x, 0.f) - log1pf(expf(-fabsf(x)));
}

// Keep the two terms separate until the caller subtracts the group cutoff.
ELMAN_EXPERT_HD inline void expert_pair(const float* values, int width, bool raw, bool logistic,
                                        float& peak, float& correction) {
    for (int i = 0; i < width; ++i) {
        if (values[i] != values[i]) {
            peak = values[i];
            correction = 0.0f;
            return;
        }
    }
    float hi = fmaxf(values[0], values[1]);
    float lo = fminf(values[0], values[1]);
    for (int i = 2; i < width; ++i) {
        lo = fmaxf(lo, fminf(hi, values[i]));
        hi = fmaxf(hi, values[i]);
    }
    if (!raw) {
        // Already bias-adjusted probabilities. The mean preserves the sum
        // ordering without overflowing when both offsets are large.
        peak = float((double(hi) + lo) * .5);
        correction = 0.f;
        return;
    }
    float sign = 1.f;
    if (logistic) {
        if (hi == -lo) {
            peak = correction = 0.f;
            return;
        }
        // Above a probability sum of one, rank the complements in reverse.
        sign = hi > -lo ? -1.f : 1.f;
        const float x = expert_log_sigmoid(sign > 0 ? hi : -lo);
        lo = expert_log_sigmoid(sign > 0 ? lo : -hi);
        hi = x;
    }
    peak = sign * hi;
    correction = (hi == -INFINITY || hi == INFINITY) ? 0.f : sign * log1pf(expf(lo - hi));
}
} // namespace elman
#undef ELMAN_EXPERT_HD
