#pragma once
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define ELMAN_PRODUCT_HD __host__ __device__
#else
#define ELMAN_PRODUCT_HD
#endif

namespace elman::product_math {
// Keep the common case in the original reduction order. Recompute only
// rows where an intermediate leaves the normal range of the accumulator.
template<class T>
ELMAN_PRODUCT_HD inline bool normal(T value) {
    const double magnitude = ::fabs(double(value));
    return sizeof(T) == sizeof(float) ? magnitude >= FLT_MIN && magnitude <= FLT_MAX :
                                        magnitude >= DBL_MIN && magnitude <= DBL_MAX;
}

template<class T>
ELMAN_PRODUCT_HD inline bool multiply(T& value, T factor) {
    const T previous = value;
    value *= factor;
    return normal(value) || (value == 0 && (previous == 0 || factor == 0));
}

// Factor powers of two out of the product. Count exceptional factors so
// excluding one input never divides by zero, infinity or a rounded product.
struct ScaledProduct {
    double fraction = 1.;
    int64_t exponent = 0;
    int64_t zeros = 0, infinities = 0, nans = 0;

    ELMAN_PRODUCT_HD void multiply(double x) {
        if (x == 0. || !(::fabs(x) <= DBL_MAX)) {
            zeros += x == 0.;
            infinities += ::fabs(x) == INFINITY;
            nans += x != x;
            fraction *= ::copysign(1., x);
            return;
        }
        int shift = 0;
        const double part = ::frexp(x, &shift);
        exponent += shift;
        fraction = ::frexp(fraction * part, &shift);
        exponent += shift;
    }

    ELMAN_PRODUCT_HD double excluding(double x) const {
        const bool zero = zeros > int(x == 0.);
        const bool infinite = infinities > int(::fabs(x) == INFINITY);
        if (nans > int(x != x) || (zero && infinite)) {
            return NAN;
        }
        const double sign = fraction * ::copysign(1., x);
        if (zero || infinite) {
            return ::copysign(infinite ? INFINITY : 0., sign);
        }
        int shift = 0;
        const double part = x != 0. && ::fabs(x) <= DBL_MAX ? ::frexp(x, &shift) : ::copysign(1., x);
        const int64_t power = exponent - shift;
        return ::ldexp(fraction / part, power > INT_MAX ? INT_MAX : power < INT_MIN ? INT_MIN : int(power));
    }
};

template<class T, class Read>
ELMAN_PRODUCT_HD inline T reduce(int base, int length, int inner, Read input) {
    T value = 1;
    for (int j = 0; j < length; ++j) {
        value *= input(base + j * inner);
        if (!normal(value)) {
            // After an exact zero no exponent can be recovered. Finish in
            // the same order to preserve signs and zero times infinity.
            if (value == 0 && input(base + j * inner) == 0) {
                for (int k = j + 1; k < length; ++k) {
                    value *= input(base + k * inner);
                }
                return value;
            }
            ScaledProduct product;
            for (int k = 0; k < length; ++k) {
                product.multiply(input(base + k * inner));
            }
            return T(product.excluding(1.));
        }
    }
    return value;
}

template<class T, class Read>
ELMAN_PRODUCT_HD inline void gradient(T* output, T upstream, int base, int length, int inner, Read input) {
    T prefix = 1;
    bool valid = true;
    for (int j = 0; j < length; ++j) {
        const int index = base + j * inner;
        output[index] = prefix;
        if (j + 1 < length) {
            valid = multiply(prefix, input(index));
            if (!valid) {
                break;
            }
        }
    }
    T suffix = 1;
    for (int j = length - 1; valid && j >= 0; --j) {
        const int index = base + j * inner;
        valid = multiply(output[index], suffix);
        output[index] *= upstream;
        if (valid && j > 0) {
            valid = multiply(suffix, input(index));
        }
    }
    if (!valid) {
        ScaledProduct product;
        product.multiply(upstream);
        for (int j = 0; j < length; ++j) {
            product.multiply(input(base + j * inner));
        }
        for (int j = 0; j < length; ++j) {
            const int index = base + j * inner;
            output[index] = T(product.excluding(input(index)));
        }
    }
}
} // namespace elman::product_math
#undef ELMAN_PRODUCT_HD
