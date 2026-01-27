#include "quantization.h"
#include <cmath>
#include <limits>

namespace qie {
namespace {

// Round-half-away-from-zero, then clamp into [lo, hi].
inline int32_t round_and_clamp(float v, int32_t lo, int32_t hi) {
    if (!std::isfinite(v)) {
        return v > 0.0f ? hi : lo;
    }
    const float r = std::round(v);
    if (r <= static_cast<float>(lo)) return lo;
    if (r >= static_cast<float>(hi)) return hi;
    return static_cast<int32_t>(r);
}

}  // namespace

void Quantizer::compute_quantization_params(
    float min_val, float max_val,
    int32_t qmin, int32_t qmax,
    QuantizationParams& params
) {
    // The affine mapping must be able to represent 0.0 exactly, so the observed
    // range is widened to straddle it.
    min_val = std::min(0.0f, min_val);
    max_val = std::max(0.0f, max_val);

    const float range = max_val - min_val;
    if (!(range > 1e-8f)) {
        params.scale = 1.0f;
        params.zero_point = 0;
        return;
    }

    params.scale = range / static_cast<float>(qmax - qmin);

    // Solve `0 == (zp_float - zp) * scale` for the integer code of real 0:
    //   x = (q - zp) * scale  ->  min_val = (qmin - zp) * scale
    //   => zp = qmin - min_val / scale
    // The previous implementation used `round(-min_val / scale)`, dropping the
    // qmin term entirely, which pinned zero_point at the top of the range and
    // saturated every positive value.
    const float zp_float = static_cast<float>(qmin) - min_val / params.scale;
    params.zero_point = round_and_clamp(zp_float, qmin, qmax);
}

std::vector<int8_t> Quantizer::quantize_int8(
    const std::vector<float>& values,
    QuantizationParams& params
) {
    if (values.empty()) {
        params = QuantizationParams{};
        return {};
    }

    float min_val = values[0];
    float max_val = values[0];
    for (float v : values) {
        min_val = std::min(min_val, v);
        max_val = std::max(max_val, v);
    }

    compute_quantization_params(min_val, max_val, kInt8Min, kInt8Max, params);

    std::vector<int8_t> quantized(values.size());
    const float inv_scale = 1.0f / params.scale;

    for (size_t i = 0; i < values.size(); ++i) {
        const float scaled = values[i] * inv_scale + static_cast<float>(params.zero_point);
        quantized[i] = static_cast<int8_t>(round_and_clamp(scaled, kInt8Min, kInt8Max));
    }

    return quantized;
}

std::vector<int8_t> Quantizer::quantize_int8_symmetric(
    const std::vector<float>& values,
    QuantizationParams& params
) {
    if (values.empty()) {
        params = QuantizationParams{};
        return {};
    }

    float max_abs = 0.0f;
    for (float v : values) {
        max_abs = std::max(max_abs, std::fabs(v));
    }

    params.zero_point = 0;
    // kInt8Min is -128, but the symmetric grid uses +/-127 so that negation
    // stays representable and the mapping is exactly odd.
    params.scale = (max_abs > 1e-12f) ? (max_abs / static_cast<float>(kInt8Max)) : 1.0f;

    const float inv_scale = 1.0f / params.scale;
    std::vector<int8_t> quantized(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        quantized[i] =
            static_cast<int8_t>(round_and_clamp(values[i] * inv_scale, -kInt8Max, kInt8Max));
    }
    return quantized;
}

std::vector<float> Quantizer::dequantize_int8(
    const std::vector<int8_t>& values,
    const QuantizationParams& params
) {
    std::vector<float> dequantized(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        dequantized[i] =
            (static_cast<float>(values[i]) - static_cast<float>(params.zero_point)) * params.scale;
    }
    return dequantized;
}

std::vector<int8_t> Quantizer::quantize_int4(
    const std::vector<float>& values,
    QuantizationParams& params
) {
    if (values.empty()) {
        params = QuantizationParams{};
        return {};
    }

    float min_val = values[0];
    float max_val = values[0];
    for (float v : values) {
        min_val = std::min(min_val, v);
        max_val = std::max(max_val, v);
    }

    compute_quantization_params(min_val, max_val, kInt4Min, kInt4Max, params);

    std::vector<int8_t> packed((values.size() + 1) / 2);
    const float inv_scale = 1.0f / params.scale;

    for (size_t i = 0; i < values.size(); i += 2) {
        const float scaled0 = values[i] * inv_scale + static_cast<float>(params.zero_point);
        const int32_t quant0 = round_and_clamp(scaled0, kInt4Min, kInt4Max);

        // An absent odd tail element is encoded as the zero point, which
        // dequantizes to 0.0 rather than to a spurious value.
        int32_t quant1 = params.zero_point;
        if (i + 1 < values.size()) {
            const float scaled1 = values[i + 1] * inv_scale + static_cast<float>(params.zero_point);
            quant1 = round_and_clamp(scaled1, kInt4Min, kInt4Max);
        }

        // Low nibble = first value, high nibble = second value.
        packed[i / 2] = static_cast<int8_t>(((quant1 & 0xF) << 4) | (quant0 & 0xF));
    }

    return packed;
}

std::vector<float> Quantizer::dequantize_int4(
    const std::vector<int8_t>& packed_values,
    const QuantizationParams& params,
    size_t count
) {
    const size_t available = packed_values.size() * 2;
    const size_t total = (count == 0 || count > available) ? available : count;

    std::vector<float> dequantized;
    dequantized.reserve(total);

    for (size_t i = 0; i < total; ++i) {
        const uint8_t byte = static_cast<uint8_t>(packed_values[i / 2]);
        int32_t nibble = (i % 2 == 0) ? (byte & 0xF) : ((byte >> 4) & 0xF);
        if (nibble > kInt4Max) nibble -= 16;  // sign extend 4 -> 32 bits
        dequantized.push_back(
            (static_cast<float>(nibble) - static_cast<float>(params.zero_point)) * params.scale);
    }

    return dequantized;
}

}  // namespace qie
