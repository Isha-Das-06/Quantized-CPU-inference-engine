#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace qie {

// SIMD kernels for the quantized inference path.
//
// Every kernel has a scalar reference implementation and an AVX2 implementation
// selected at compile time via __AVX2__ (set by -mavx2/-march=native on GCC and
// Clang, and by /arch:AVX2 on MSVC). Both paths are numerically identical for
// the integer kernels; the FP32 reductions may differ in the last ulp because
// the vector path sums in a different order.
class AVX2Kernels {
public:
    // True when this translation unit was compiled with AVX2 enabled.
    static bool avx2_enabled();

    // INT8 matrix multiply with per-tensor or per-channel requantization.
    //
    //   A: (m x k) row-major int8
    //   B: (k x n) row-major int8
    //   C: (m x n) int32, overwritten
    //
    // The int32 dot product is accumulated exactly, `bias` (already expressed in
    // the A*B product domain, one entry per output column) is added, and the
    // result is requantized into `scale_C`:
    //
    //   C[i][j] = round( (dot + bias[j]) * scale_A[i] * scale_B[j] / scale_C )
    //
    // scale_A_count must be 1 (per-tensor) or m (per-row of A).
    // scale_B_count must be 1 (per-tensor) or n (per-column of B).
    // Passing m/n here is what makes per-channel quantization actually
    // per-channel; a count of 1 broadcasts the single scale.
    static void matmul_int8(
        const int8_t* A, const int8_t* B, int32_t* C,
        int m, int k, int n,
        const float* scale_A, int scale_A_count,
        const float* scale_B, int scale_B_count,
        float scale_C,
        const int32_t* bias = nullptr
    );

    // Same as matmul_int8, but takes B already transposed to (n x k) row-major.
    //
    // matmul_int8 has to transpose B internally, which costs O(k*n) -- the same
    // order as the whole product when m is small. Callers that reuse a weight
    // matrix across calls (the inference engine does) should transpose once and
    // come through here instead, so a batch-1 forward pass is not dominated by
    // repacking weights that never changed.
    static void matmul_int8_bt(
        const int8_t* A, const int8_t* Bt, int32_t* C,
        int m, int k, int n,
        const float* scale_A, int scale_A_count,
        const float* scale_B, int scale_B_count,
        float scale_C,
        const int32_t* bias = nullptr
    );

    // ReLU on affine-quantized int32 data.
    //
    // Under asymmetric quantization the real value 0 is encoded as
    // zero_point_out, not as integer 0, so the clamp floor is the zero point.
    static void relu_int8(
        int32_t* data, int size,
        float scale_out, int32_t zero_point_out
    );

    // GELU (tanh approximation) on affine-quantized int32 data.
    // Dequantizes with (q - zero_point) * scale, applies GELU, requantizes.
    static void gelu_int8(
        int32_t* data, int size,
        float scale_out, int32_t zero_point_out
    );

    // FP32 activations, used by the non-quantized inference path.
    static void relu_fp32(float* data, int size);
    static void gelu_fp32(float* data, int size);

    // Softmax over one contiguous vector (numerically stable).
    static void softmax_fp32(
        float* data, int size
    );

    // Layer normalization over one contiguous vector.
    static void layer_norm_fp32(
        float* x, int size,
        float eps = 1e-5f
    );

    // Batch normalization (inference mode). gamma/beta/running_mean/running_var
    // each hold `channels` entries and are applied across the channel axis of an
    // `outer x channels` buffer.
    static void batch_norm_fp32(
        float* x, int outer, int channels,
        const float* gamma, const float* beta,
        const float* running_mean, const float* running_var,
        float eps = 1e-5f
    );
};

}  // namespace qie
