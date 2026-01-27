#pragma once

#include <vector>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <algorithm>

namespace qie {

// Affine (asymmetric) quantization parameters.
//
//   quantize:   q = clip(round(x / scale) + zero_point, qmin, qmax)
//   dequantize: x = (q - zero_point) * scale
//
// zero_point is the integer code that represents exact 0.0, which is why it is
// derived as `qmin - round(min_val / scale)` and NOT as `round(-min_val/scale)`.
struct QuantizationParams {
    float scale = 1.0f;
    int32_t zero_point = 0;
};

class Quantizer {
public:
    // Integer ranges for the supported widths.
    static constexpr int32_t kInt8Min = -128;
    static constexpr int32_t kInt8Max = 127;
    static constexpr int32_t kInt4Min = -8;
    static constexpr int32_t kInt4Max = 7;

    // Quantize FP32 values to INT8
    static std::vector<int8_t> quantize_int8(
        const std::vector<float>& values,
        QuantizationParams& params
    );

    // Quantize FP32 values to INT8 with a symmetric mapping (zero_point == 0,
    // scale == max|x| / 127).
    //
    // The integer matmul multiplies raw codes, so any nonzero zero point would
    // leak a cross term into every dot product. Re-centering asymmetric codes
    // after the fact does not work either: for a non-negative tensor (anything
    // downstream of a ReLU) the shifted codes run to +255 and clamp at 127,
    // discarding half the range. Quantizing symmetrically in the first place
    // keeps the whole range and makes the kernel exact.
    static std::vector<int8_t> quantize_int8_symmetric(
        const std::vector<float>& values,
        QuantizationParams& params
    );

    // Dequantize INT8 values back to FP32
    static std::vector<float> dequantize_int8(
        const std::vector<int8_t>& values,
        const QuantizationParams& params
    );

    // Quantize FP32 values to INT4 (two nibbles packed per int8)
    static std::vector<int8_t> quantize_int4(
        const std::vector<float>& values,
        QuantizationParams& params
    );

    // Dequantize INT4 values back to FP32.
    //
    // `count` is the number of logical elements to produce. Packing is lossy
    // about length -- a byte always holds two nibbles -- so an odd-length input
    // cannot be recovered from `packed_values.size()` alone. Pass 0 to return
    // all 2*packed_values.size() nibbles.
    static std::vector<float> dequantize_int4(
        const std::vector<int8_t>& packed_values,
        const QuantizationParams& params,
        size_t count = 0
    );

    // Derive scale/zero_point for an arbitrary integer range from observed
    // min/max. The observed range is always widened to include 0.0 so that the
    // zero point is representable.
    static void compute_quantization_params(
        float min_val, float max_val,
        int32_t qmin, int32_t qmax,
        QuantizationParams& params
    );
};

}  // namespace qie
