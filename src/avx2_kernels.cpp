#include "avx2_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #include <immintrin.h>
  #define QIE_X86 1
#endif

namespace qie {
namespace {

// pi is not guaranteed to be in <cmath> as M_PI -- it is a POSIX extension, and
// MSVC hides it behind _USE_MATH_DEFINES. Both the old kernel and the old engine
// referenced it unguarded and so did not compile at all.
constexpr float kSqrt2OverPi = 0.7978845608028654f;  // sqrt(2/pi)
constexpr float kGeluCoeff   = 0.044715f;

inline float gelu_scalar(float x) {
    const float inner = kSqrt2OverPi * (x + kGeluCoeff * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

// Round-half-away-from-zero, saturating into int32.
inline int32_t round_to_int32(float v) {
    if (!std::isfinite(v)) {
        return v > 0.0f ? std::numeric_limits<int32_t>::max()
                        : std::numeric_limits<int32_t>::min();
    }
    const float r = std::round(v);
    if (r <= -2147483648.0f) return std::numeric_limits<int32_t>::min();
    if (r >=  2147483647.0f) return std::numeric_limits<int32_t>::max();
    return static_cast<int32_t>(r);
}

#if defined(QIE_X86) && defined(__AVX2__)

inline int32_t hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline float hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

inline float hmax_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_max_ps(lo, hi);
    s = _mm_max_ps(s, _mm_movehl_ps(s, s));
    s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

// Exact int8 dot product.
//
// int8 operands are widened to int16 and fed to vpmaddwd, which multiplies
// signed 16-bit lanes and adds adjacent pairs into int32. That is correct for
// signed*signed, unlike vpmaddubsw, which requires an unsigned operand and
// saturates. Two independent accumulators hide the multiply-add latency.
//
// Overflow headroom: each product is at most 128*128, so each vpmaddwd result is
// at most 2^15 and a lane can absorb k/16 of them. int32 saturates only past
// k of roughly 2^20, far beyond any realistic inner dimension.
inline int32_t dot_int8(const int8_t* a, const int8_t* b, int k) {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();

    int p = 0;
    for (; p + 32 <= k; p += 32) {
        const __m256i a0 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + p)));
        const __m256i b0 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + p)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));

        const __m256i a1 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + p + 16)));
        const __m256i b1 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + p + 16)));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b1));
    }
    for (; p + 16 <= k; p += 16) {
        const __m256i a0 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + p)));
        const __m256i b0 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + p)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
    }

    int32_t sum = hsum_epi32(_mm256_add_epi32(acc0, acc1));
    for (; p < k; ++p) {
        sum += static_cast<int32_t>(a[p]) * static_cast<int32_t>(b[p]);
    }
    return sum;
}

#else  // scalar reference

inline int32_t dot_int8(const int8_t* a, const int8_t* b, int k) {
    int32_t sum = 0;
    for (int p = 0; p < k; ++p) {
        sum += static_cast<int32_t>(a[p]) * static_cast<int32_t>(b[p]);
    }
    return sum;
}

#endif

}  // namespace

bool AVX2Kernels::avx2_enabled() {
#if defined(QIE_X86) && defined(__AVX2__)
    return true;
#else
    return false;
#endif
}

void AVX2Kernels::matmul_int8(
    const int8_t* A, const int8_t* B, int32_t* C,
    int m, int k, int n,
    const float* scale_A, int scale_A_count,
    const float* scale_B, int scale_B_count,
    float scale_C,
    const int32_t* bias
) {
    if (m <= 0 || n <= 0 || k <= 0) return;

    // B is (k x n) row-major, so walking a column strides by n, which defeats
    // both the vector loads and the cache. Transposing once into (n x k) turns
    // every dot product into two contiguous streams.
    std::vector<int8_t> Bt(static_cast<size_t>(n) * static_cast<size_t>(k));
    for (int p = 0; p < k; ++p) {
        const int8_t* src = B + static_cast<size_t>(p) * n;
        for (int j = 0; j < n; ++j) {
            Bt[static_cast<size_t>(j) * k + p] = src[j];
        }
    }

    matmul_int8_bt(A, Bt.data(), C, m, k, n,
                   scale_A, scale_A_count, scale_B, scale_B_count, scale_C, bias);
}

void AVX2Kernels::matmul_int8_bt(
    const int8_t* A, const int8_t* Bt, int32_t* C,
    int m, int k, int n,
    const float* scale_A, int scale_A_count,
    const float* scale_B, int scale_B_count,
    float scale_C,
    const int32_t* bias
) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    if (scale_C == 0.0f) scale_C = 1.0f;

    const float inv_scale_C = 1.0f / scale_C;

    for (int i = 0; i < m; ++i) {
        const int8_t* a_row = A + static_cast<size_t>(i) * k;
        // Per-row (per-channel) scale for A, or the single broadcast scale.
        const float sa = scale_A ? scale_A[scale_A_count > 1 ? i : 0] : 1.0f;

        for (int j = 0; j < n; ++j) {
            int32_t acc = dot_int8(a_row, Bt + static_cast<size_t>(j) * k, k);
            if (bias) acc += bias[j];

            // Per-column (per-channel) scale for B, or the single broadcast one.
            const float sb = scale_B ? scale_B[scale_B_count > 1 ? j : 0] : 1.0f;
            C[static_cast<size_t>(i) * n + j] =
                round_to_int32(static_cast<float>(acc) * sa * sb * inv_scale_C);
        }
    }
}

void AVX2Kernels::relu_int8(
    int32_t* data, int size,
    float /*scale_out*/, int32_t zero_point_out
) {
    if (size <= 0) return;

    // Under asymmetric quantization the real value 0 is encoded as
    // zero_point_out, so clamping at integer 0 would either clip live values or
    // leak negative ones through, depending on the sign of the zero point.
    int i = 0;
#if defined(QIE_X86) && defined(__AVX2__)
    const __m256i zp = _mm256_set1_epi32(zero_point_out);
    for (; i + 8 <= size; i += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), _mm256_max_epi32(v, zp));
    }
#endif
    for (; i < size; ++i) {
        data[i] = std::max(zero_point_out, data[i]);
    }
}

void AVX2Kernels::gelu_int8(
    int32_t* data, int size,
    float scale_out, int32_t zero_point_out
) {
    if (size <= 0) return;
    if (scale_out == 0.0f) scale_out = 1.0f;

    // Dequantization is (q - zero_point) * scale. The old kernel computed
    // q * (1/scale), wrong in both the offset and the direction of the scale, so
    // GELU was evaluated on inputs off by a factor of scale^2.
    const float inv_scale = 1.0f / scale_out;
    const float zp = static_cast<float>(zero_point_out);

    // The tanh in the GELU approximation has no AVX2 instruction, and a vector
    // polynomial would trade accuracy for speed, so the transcendental stays
    // scalar and exact here.
    for (int i = 0; i < size; ++i) {
        const float x = (static_cast<float>(data[i]) - zp) * scale_out;
        data[i] = round_to_int32(gelu_scalar(x) * inv_scale + zp);
    }
}

void AVX2Kernels::relu_fp32(float* data, int size) {
    if (size <= 0) return;
    int i = 0;
#if defined(QIE_X86) && defined(__AVX2__)
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8 <= size; i += 8) {
        _mm256_storeu_ps(data + i, _mm256_max_ps(_mm256_loadu_ps(data + i), zero));
    }
#endif
    for (; i < size; ++i) {
        data[i] = std::max(0.0f, data[i]);
    }
}

void AVX2Kernels::gelu_fp32(float* data, int size) {
    for (int i = 0; i < size; ++i) {
        data[i] = gelu_scalar(data[i]);
    }
}

void AVX2Kernels::softmax_fp32(float* data, int size) {
    if (size <= 0) return;

    // Pass 1: maximum, for numerical stability.
    float max_val = data[0];
    int i = 0;
#if defined(QIE_X86) && defined(__AVX2__)
    if (size >= 8) {
        __m256 vmax = _mm256_loadu_ps(data);
        for (i = 8; i + 8 <= size; i += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(data + i));
        }
        max_val = hmax_ps(vmax);
    }
#endif
    for (; i < size; ++i) {
        max_val = std::max(max_val, data[i]);
    }

    // Pass 2: exp(x - max) in place. std::exp is scalar; the reduction around it
    // is vectorized.
    for (int t = 0; t < size; ++t) {
        data[t] = std::exp(data[t] - max_val);
    }

    float sum = 0.0f;
    i = 0;
#if defined(QIE_X86) && defined(__AVX2__)
    {
        __m256 vsum = _mm256_setzero_ps();
        for (; i + 8 <= size; i += 8) {
            vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(data + i));
        }
        sum = hsum_ps(vsum);
    }
#endif
    for (; i < size; ++i) {
        sum += data[i];
    }

    // Pass 3: normalize. A degenerate sum would otherwise emit inf or nan.
    if (!(sum > 0.0f) || !std::isfinite(sum)) {
        const float uniform = 1.0f / static_cast<float>(size);
        for (int t = 0; t < size; ++t) data[t] = uniform;
        return;
    }

    const float inv_sum = 1.0f / sum;
    i = 0;
#if defined(QIE_X86) && defined(__AVX2__)
    {
        const __m256 vinv = _mm256_set1_ps(inv_sum);
        for (; i + 8 <= size; i += 8) {
            _mm256_storeu_ps(data + i, _mm256_mul_ps(_mm256_loadu_ps(data + i), vinv));
        }
    }
#endif
    for (; i < size; ++i) {
        data[i] *= inv_sum;
    }
}

void AVX2Kernels::layer_norm_fp32(float* x, int size, float eps) {
    if (size <= 0) return;

    float sum = 0.0f;
    int i = 0;
#if defined(QIE_X86) && defined(__AVX2__)
    {
        __m256 vsum = _mm256_setzero_ps();
        for (; i + 8 <= size; i += 8) {
            vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(x + i));
        }
        sum = hsum_ps(vsum);
    }
#endif
    for (; i < size; ++i) sum += x[i];
    const float mean = sum / static_cast<float>(size);

    // Two-pass variance: sum (x - mean)^2 directly rather than E[x^2] - E[x]^2,
    // which cancels catastrophically when the mean is large relative to spread.
    float var = 0.0f;
    i = 0;
#if defined(QIE_X86) && defined(__AVX2__)
    {
        const __m256 vmean = _mm256_set1_ps(mean);
        __m256 vvar = _mm256_setzero_ps();
        for (; i + 8 <= size; i += 8) {
            const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
            vvar = _mm256_add_ps(vvar, _mm256_mul_ps(d, d));
        }
        var = hsum_ps(vvar);
    }
#endif
    for (; i < size; ++i) {
        const float d = x[i] - mean;
        var += d * d;
    }
    var /= static_cast<float>(size);

    const float inv_std = 1.0f / std::sqrt(var + eps);
    i = 0;
#if defined(QIE_X86) && defined(__AVX2__)
    {
        const __m256 vmean = _mm256_set1_ps(mean);
        const __m256 vinv  = _mm256_set1_ps(inv_std);
        for (; i + 8 <= size; i += 8) {
            const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(d, vinv));
        }
    }
#endif
    for (; i < size; ++i) {
        x[i] = (x[i] - mean) * inv_std;
    }
}

void AVX2Kernels::batch_norm_fp32(
    float* x, int outer, int channels,
    const float* gamma, const float* beta,
    const float* running_mean, const float* running_var,
    float eps
) {
    if (outer <= 0 || channels <= 0) return;

    // Fold the per-channel statistics into a single affine map, instead of
    // recomputing a square root per element as the old kernel did.
    std::vector<float> scale(channels), shift(channels);
    for (int c = 0; c < channels; ++c) {
        const float inv_std = 1.0f / std::sqrt(running_var[c] + eps);
        scale[c] = gamma[c] * inv_std;
        shift[c] = beta[c] - running_mean[c] * scale[c];
    }

    for (int o = 0; o < outer; ++o) {
        float* row = x + static_cast<size_t>(o) * channels;
        int c = 0;
#if defined(QIE_X86) && defined(__AVX2__)
        for (; c + 8 <= channels; c += 8) {
            const __m256 v = _mm256_loadu_ps(row + c);
            const __m256 s = _mm256_loadu_ps(scale.data() + c);
            const __m256 b = _mm256_loadu_ps(shift.data() + c);
            _mm256_storeu_ps(row + c, _mm256_add_ps(_mm256_mul_ps(v, s), b));
        }
#endif
        for (; c < channels; ++c) {
            row[c] = row[c] * scale[c] + shift[c];
        }
    }
}

}  // namespace qie
