#include "kernel.h"
#include "Core/LocalFunction.h"
#include "Kernals/affine_quantization_math.h"
#include "Backends/CpuParallel.h"

namespace elman {
namespace {
struct AffineReader {
    double operator()(const uint32_t* values, int index, int dtype) const {
        return dtype == int(DType::Float64) ? reinterpret_cast<const double*>(values)[index] : cpu_read(values, index, dtype);
    }
};
}
void launch_affine_quantization_cpu(AffineQuantization operation, uint32_t* out, const uint32_t* input,
                                    const uint32_t* scales, const uint32_t* zeros, const uint32_t* indices,
                                    const KernelParams& p) {
    const unsigned bits = quantized_storage_bits(DType(p.output_dtype()));
    if (!p.output_count()) return;
    if (operation == AffineQuantization::Dequantize && p.attribute(0) == 32 &&
        p.input_dtype(KernelInput::A) == int(DType::QUInt8) && p.input_dtype(KernelInput::B) == int(DType::Float32) &&
        p.input_dtype(KernelInput::C) == int(DType::Int32) && p.output_dtype() == int(DType::Float32) &&
        p.input_rank(KernelInput::A) == 2 && p.input_shape(KernelInput::A, 1) % 32 == 0) {
        const int rows = p.input_shape(KernelInput::A, 0), groups = p.input_shape(KernelInput::A, 1) / 32;
        bool contiguous = true;
        for (auto parameter : {KernelInput::B, KernelInput::C})
            contiguous = contiguous && p.input_rank(parameter) == 2 && p.input_shape(parameter, 0) == rows &&
                p.input_shape(parameter, 1) == groups && p.input_stride(parameter, 0) == groups && p.input_stride(parameter, 1) == 1;
        if (contiguous) {
            const auto* codes = reinterpret_cast<const uint8_t*>(input);
            const auto* factors = reinterpret_cast<const float*>(scales);
            const auto* offsets = reinterpret_cast<const int32_t*>(zeros);
            auto* output = reinterpret_cast<float*>(out);
            parallel_for_cpu(int64_t(rows) * groups, 8192, [&](int64_t begin, int64_t end) {
                for (int64_t group = begin; group < end; ++group) {
                    const float factor = factors[group]; const int zero = offsets[group];
                    const bool valid = std::isfinite(factor) && factor > 0 && zero >= 0 && zero <= 255;
                    for (int column = 0; column < 32; ++column) {
                        const auto index = group * 32 + column;
                        output[index] = valid ? float(int(codes[index]) - zero) * factor : 0.f;
                    }
                }
            });
            return;
        }
    }
    const int rank = p.input_rank(KernelInput::A);
    const int columns = rank ? p.input_shape(KernelInput::A, rank - 1) : 1;
    const int groups = int((int64_t(columns) + p.attribute(0) - 1) / p.attribute(0));
    const int64_t work = operation == AffineQuantization::Dequantize ? int64_t(p.output_count() / columns) * groups :
        (operation == AffineQuantization::Quantize || operation == AffineQuantization::Relu) && bits < 8 ?
        (int64_t(p.output_count()) * bits + 7) / 8 : p.output_count();
    LocalFunction execute{[&](int64_t begin, int64_t end) {
    if (operation == AffineQuantization::Dequantize) {
        const DType code_dtype = DType(p.input_dtype(KernelInput::A));
        const bool wide = p.output_dtype() == int(DType::Float64) || p.input_dtype(KernelInput::B) == int(DType::Float64);
        for (int64_t item = begin; item < end; ++item) {
            const int row = int(item / groups), group = int(item % groups);
            const int scale_index = quantization_parameter_index(KernelInput::B, row, group, p);
            const int zero_index = quantization_parameter_index(KernelInput::C, row, group, p);
            const double scale = AffineReader{}(scales, scale_index, p.input_dtype(KernelInput::B));
            const int64_t zero = affine_zero(zeros, zero_index, p.input_dtype(KernelInput::C));
            const bool valid = std::isfinite(scale) && scale > 0 && zero >= quantized_minimum(code_dtype) && zero <= quantized_maximum(code_dtype);
            const int first = group * p.attribute(0), last = int(std::min(int64_t(columns), int64_t(first) + p.attribute(0)));
            for (int column = first; column < last; ++column) {
                const int index = row * columns + column;
                const int64_t difference = quantized_code(input, uint64_t(index), code_dtype) - (valid ? zero : 0);
                const double value = !valid ? 0 : wide ? double(difference) * scale : double(float(difference) * float(scale));
                if (p.output_dtype() == int(DType::Float64)) reinterpret_cast<double*>(out)[index] = value;
                else cpu_write(out, index, float(value), p.output_dtype());
            }
        }
        return;
    }
    for (int64_t i = begin; i < end; ++i) {
        if (operation == AffineQuantization::Quantize || operation == AffineQuantization::Relu) affine_quantize_unit(int(i), operation, out, input, scales, zeros, p, AffineReader{});
        else {
            const double value = affine_decode_element(int(i), operation, input, scales, zeros, indices, p, AffineReader{});
            if (p.output_dtype() == int(DType::Float64)) reinterpret_cast<double*>(out)[i] = value;
            else cpu_write(out, int(i), float(value), p.output_dtype());
        }
    }
    }};
    parallel_for_cpu(work, 262144, execute, 32);
}
void launch_affine_quantize_cpu(uint32_t* out, const uint32_t* a, const uint32_t* b, const uint32_t* c, const KernelParams& p) {
    launch_affine_quantization_cpu(AffineQuantization::Quantize, out, a, b, c, nullptr, p);
}
void launch_affine_relu_cpu(uint32_t* out, const uint32_t* a, const uint32_t* b, const uint32_t* c, const KernelParams& p) {
    launch_affine_quantization_cpu(AffineQuantization::Relu, out, a, b, c, nullptr, p);
}
void launch_affine_dequantize_cpu(uint32_t* out, const uint32_t* a, const uint32_t* b, const uint32_t* c, const KernelParams& p) {
    launch_affine_quantization_cpu(AffineQuantization::Dequantize, out, a, b, c, nullptr, p);
}
void launch_affine_gemv_cpu(uint32_t* out, const uint32_t* codes, const uint32_t* scales, const uint32_t* zeros,
                            const uint32_t* x, const KernelParams& p) {
    const int columns = p.input_shape(KernelInput::A, 1);
    const int dtype = p.input_dtype(KernelInput::D);
    const DType storage = DType(p.input_dtype(KernelInput::A));
    const int group_size = p.attribute(0);
    LocalFunction execute{[&](int64_t begin, int64_t end) {
        for (int row = int(begin); row < end; ++row) {
            float sum = 0;
            for (int start = 0; start < columns; ) {
                const int group = start / group_size;
                const int si = quantization_parameter_index(KernelInput::B, row, group, p);
                const int zi = quantization_parameter_index(KernelInput::C, row, group, p);
                const int64_t zero = affine_zero(zeros, zi, p.input_dtype(KernelInput::C));
                const double scale = AffineReader{}(scales, si, p.input_dtype(KernelInput::B));
                const int stop = start + std::min(group_size, columns - start);
                if (scale > 0 && std::isfinite(scale) && zero >= quantized_minimum(storage) && zero <= quantized_maximum(storage)) {
                    for (int col = start; col < stop; ++col) {
                        const int64_t value = quantized_code(codes, row * columns + col, storage) - zero;
                        float w = p.input_dtype(KernelInput::B) == int(DType::Float64) ?
                                  float(double(value) * scale) : float(value) * float(scale);
                        if (dtype == int(DType::Float16)) {
                            w = numeric::half_to_float(numeric::float_to_half(w));
                        } else if (dtype == int(DType::BFloat16)) {
                            w = numeric::bfloat_to_float(numeric::float_to_bfloat(w));
                        }
                        sum += cpu_read(x, col, dtype) * w;
                    }
                }
                start = stop;
            }
            out[row] = cpu_bits(sum);
        }
    }};
    parallel_for_cpu(p.output_count(), std::max(1, 65536 / columns), execute, 8);
}
void launch_affine_embedding_cpu(uint32_t* out, const uint32_t* a, const uint32_t* b, const uint32_t* c, const uint32_t* d, const KernelParams& p) {
    launch_affine_quantization_cpu(AffineQuantization::Embedding, out, a, b, c, d, p);
}
} // namespace elman
