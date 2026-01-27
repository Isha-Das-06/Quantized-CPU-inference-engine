// Correctness tests for the quantization / kernel / engine stack.
//
// Each test pins down a property that was previously broken, so a regression
// shows up as a named failure rather than as a slightly worse benchmark number.

#include "avx2_kernels.h"
#include "inference_engine.h"
#include "model.h"
#include "quantization.h"
#include "tensor.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace qie;

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("  FAIL  %s\n", what.c_str());
    } else {
        std::printf("  ok    %s\n", what.c_str());
    }
}

void check_near(double got, double want, double tol, const std::string& what) {
    const bool ok = std::fabs(got - want) <= tol;
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("  FAIL  %s (got %.6g, want %.6g, tol %.3g)\n",
                    what.c_str(), got, want, tol);
    } else {
        std::printf("  ok    %s\n", what.c_str());
    }
}

std::mt19937& rng() {
    static std::mt19937 gen(12345);  // fixed seed: tests must be reproducible
    return gen;
}

std::vector<float> random_vec(size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng());
    return v;
}

// ---------------------------------------------------------------- quantization

void test_int8_roundtrip() {
    std::printf("\n[quantization] INT8 round trip\n");

    const std::vector<float> v = random_vec(4096, -3.0f, 5.0f);
    QuantizationParams p;
    const auto q = Quantizer::quantize_int8(v, p);
    const auto d = Quantizer::dequantize_int8(q, p);

    float max_err = 0.0f;
    for (size_t i = 0; i < v.size(); ++i) {
        max_err = std::max(max_err, std::fabs(v[i] - d[i]));
    }

    // An affine 8-bit grid can always land within half a step. The old
    // zero-point formula produced errors on the order of the full range.
    check(max_err <= p.scale * 0.5f + 1e-6f,
          "max round-trip error is within half a quantization step");

    // Codes must span the range, not pile up against one end.
    int8_t lo = 127, hi = -128;
    for (int8_t c : q) { lo = std::min(lo, c); hi = std::max(hi, c); }
    check(hi - lo > 200, "quantized codes span most of the int8 range");
}

void test_zero_is_representable() {
    std::printf("\n[quantization] zero point encodes exact zero\n");

    std::vector<float> v = random_vec(512, -1.0f, 4.0f);
    v.push_back(0.0f);

    QuantizationParams p;
    const auto q = Quantizer::quantize_int8(v, p);
    const auto d = Quantizer::dequantize_int8(q, p);

    check_near(d.back(), 0.0, 1e-6, "exact 0.0 survives the round trip exactly");

    // An all-positive tensor still has to include 0 in its range.
    const std::vector<float> pos = random_vec(256, 2.0f, 6.0f);
    QuantizationParams pp;
    Quantizer::quantize_int8(pos, pp);
    const float min_repr = (static_cast<float>(Quantizer::kInt8Min) - pp.zero_point) * pp.scale;
    check(min_repr <= 0.0f + 1e-6f, "all-positive tensor still represents 0.0");
}

void test_int4_roundtrip_and_length() {
    std::printf("\n[quantization] INT4 packing\n");

    for (size_t n : {16u, 17u, 1u, 63u}) {
        const std::vector<float> v = random_vec(n, -1.0f, 1.0f);
        QuantizationParams p;
        const auto packed = Quantizer::quantize_int4(v, p);
        const auto d = Quantizer::dequantize_int4(packed, p, n);

        check(d.size() == n,
              "odd/even length " + std::to_string(n) + " dequantizes to the right count");

        float max_err = 0.0f;
        for (size_t i = 0; i < n; ++i) max_err = std::max(max_err, std::fabs(v[i] - d[i]));
        check(max_err <= p.scale * 0.5f + 1e-5f,
              "INT4 error within half a step for length " + std::to_string(n));
    }

    // Default count returns every stored nibble, including the padding one.
    const std::vector<float> v = random_vec(5, -1.0f, 1.0f);
    QuantizationParams p;
    const auto packed = Quantizer::quantize_int4(v, p);
    check(Quantizer::dequantize_int4(packed, p).size() == packed.size() * 2,
          "count=0 returns all nibbles");
}

// --------------------------------------------------------------------- kernels

void test_matmul_matches_fp32() {
    std::printf("\n[kernels] matmul_int8 against an FP32 reference\n");

    const int m = 5, k = 70, n = 9;  // deliberately not multiples of 8/16/32
    std::uniform_int_distribution<int> d(-127, 127);

    std::vector<int8_t> A(static_cast<size_t>(m) * k), B(static_cast<size_t>(k) * n);
    for (auto& x : A) x = static_cast<int8_t>(d(rng()));
    for (auto& x : B) x = static_cast<int8_t>(d(rng()));

    const float scale_a = 0.01f, scale_b = 0.02f;
    const float scale_c = scale_a * scale_b;  // lossless requantization

    std::vector<int32_t> C(static_cast<size_t>(m) * n);
    AVX2Kernels::matmul_int8(A.data(), B.data(), C.data(), m, k, n,
                             &scale_a, 1, &scale_b, 1, scale_c, nullptr);

    int32_t max_diff = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            int32_t ref = 0;
            for (int p = 0; p < k; ++p) {
                ref += static_cast<int32_t>(A[static_cast<size_t>(i) * k + p]) *
                       static_cast<int32_t>(B[static_cast<size_t>(p) * n + j]);
            }
            max_diff = std::max(max_diff, std::abs(ref - C[static_cast<size_t>(i) * n + j]));
        }
    }
    check(max_diff == 0, "vectorized dot product is bit-exact vs scalar, including the tail");
}

void test_matmul_bias_and_per_channel_scales() {
    std::printf("\n[kernels] per-channel scales and bias\n");

    const int m = 2, k = 32, n = 4;
    std::vector<int8_t> A(static_cast<size_t>(m) * k, 1);
    std::vector<int8_t> B(static_cast<size_t>(k) * n, 1);
    // dot = k for every (i, j)

    // A distinct scale per output column: if these were collapsed onto
    // scale_B[0] the four outputs would come back identical.
    const std::vector<float> scale_b = {1.0f, 2.0f, 4.0f, 8.0f};
    const float scale_a = 1.0f;
    const std::vector<int32_t> bias = {0, 0, 0, 0};

    std::vector<int32_t> C(static_cast<size_t>(m) * n);
    AVX2Kernels::matmul_int8(A.data(), B.data(), C.data(), m, k, n,
                             &scale_a, 1, scale_b.data(), n, 1.0f, bias.data());

    bool per_channel = true;
    for (int j = 0; j < n; ++j) {
        const int32_t want = static_cast<int32_t>(k * scale_b[j]);
        if (C[j] != want) per_channel = false;
    }
    check(per_channel, "each output column uses its own scale, not channel 0's");

    // Bias is added in the integer product domain, before requantization.
    const std::vector<int32_t> bias2 = {10, 20, 30, 40};
    AVX2Kernels::matmul_int8(A.data(), B.data(), C.data(), m, k, n,
                             &scale_a, 1, scale_b.data(), n, 1.0f, bias2.data());
    bool bias_ok = true;
    for (int j = 0; j < n; ++j) {
        if (C[j] != static_cast<int32_t>((k + bias2[j]) * scale_b[j])) bias_ok = false;
    }
    check(bias_ok, "bias is applied per output column before requantization");
}

void test_relu_zero_point() {
    std::printf("\n[kernels] relu_int8 clamps at the zero point\n");

    const int32_t zp = 40;
    std::vector<int32_t> data = {-100, 0, 39, 40, 41, 1000, 39, 40};
    const std::vector<int32_t> want = {40, 40, 40, 40, 41, 1000, 40, 40};

    AVX2Kernels::relu_int8(data.data(), static_cast<int>(data.size()), 0.5f, zp);
    check(data == want, "values below the zero point are raised to it, not to integer 0");

    // A negative zero point must let genuinely negative codes through.
    std::vector<int32_t> data2 = {-100, -50, -10, 0, 10, -50, -50, -50, 7};
    AVX2Kernels::relu_int8(data2.data(), static_cast<int>(data2.size()), 0.5f, -50);
    check(data2[0] == -50 && data2[1] == -50 && data2[2] == -10 && data2[8] == 7,
          "negative zero point does not clip valid negative codes");
}

void test_gelu_dequant_direction() {
    std::printf("\n[kernels] gelu_int8 dequantizes in the right direction\n");

    const float scale = 0.05f;
    const int32_t zp = 3;

    std::vector<int32_t> data;
    std::vector<float> expect;
    for (int32_t q = -40; q <= 40; ++q) {
        data.push_back(q);
        const float x = (static_cast<float>(q) - zp) * scale;   // correct dequant
        const float g = 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
        expect.push_back(g);
    }

    AVX2Kernels::gelu_int8(data.data(), static_cast<int>(data.size()), scale, zp);

    float max_err = 0.0f;
    for (size_t i = 0; i < data.size(); ++i) {
        const float got = (static_cast<float>(data[i]) - zp) * scale;
        max_err = std::max(max_err, std::fabs(got - expect[i]));
    }
    // Only the requantization step should cost accuracy: half a step.
    check(max_err <= scale * 0.5f + 1e-5f,
          "GELU output matches FP32 GELU of the correctly dequantized input");

    // GELU is monotone-ish and must not blow up: with scale != 1 the old
    // implementation applied the scale the wrong way and saturated.
    check(data.front() < data.back(), "GELU preserves ordering across the range");
}

void test_softmax_and_layernorm() {
    std::printf("\n[kernels] softmax / layer norm\n");

    std::vector<float> s = random_vec(37, -5.0f, 5.0f);
    AVX2Kernels::softmax_fp32(s.data(), static_cast<int>(s.size()));
    double sum = 0.0;
    bool all_pos = true;
    for (float x : s) { sum += x; if (!(x > 0.0f)) all_pos = false; }
    check_near(sum, 1.0, 1e-5, "softmax sums to 1");
    check(all_pos, "softmax outputs are positive");

    // Large offsets must not overflow: the max-subtraction has to bite.
    std::vector<float> big(16, 10000.0f);
    big[3] = 10001.0f;
    AVX2Kernels::softmax_fp32(big.data(), 16);
    bool finite = true;
    for (float x : big) if (!std::isfinite(x)) finite = false;
    check(finite, "softmax is finite for large inputs");

    std::vector<float> ln = random_vec(64, 100.0f, 104.0f);  // large mean, small spread
    AVX2Kernels::layer_norm_fp32(ln.data(), static_cast<int>(ln.size()));
    double mean = 0.0;
    for (float x : ln) mean += x;
    mean /= ln.size();
    double var = 0.0;
    for (float x : ln) var += (x - mean) * (x - mean);
    var /= ln.size();
    check_near(mean, 0.0, 1e-3, "layer norm produces zero mean");
    check_near(var, 1.0, 1e-2, "layer norm produces unit variance despite a large offset");
}

void test_batch_norm_channels() {
    std::printf("\n[kernels] batch_norm applies stats per channel\n");

    const int outer = 3, channels = 4;
    std::vector<float> x(static_cast<size_t>(outer) * channels);
    for (int o = 0; o < outer; ++o)
        for (int c = 0; c < channels; ++c)
            x[o * channels + c] = static_cast<float>(c + 1);

    const std::vector<float> gamma = {1, 1, 1, 1};
    const std::vector<float> beta = {0, 0, 0, 0};
    const std::vector<float> mean = {1, 2, 3, 4};
    const std::vector<float> var = {1, 1, 1, 1};

    AVX2Kernels::batch_norm_fp32(x.data(), outer, channels, gamma.data(), beta.data(),
                                 mean.data(), var.data(), 0.0f);

    bool ok = true;
    for (float v : x) if (std::fabs(v) > 1e-5f) ok = false;
    check(ok, "each channel is normalized by its own running statistics across rows");
}

// ---------------------------------------------------------------------- tensor

void test_tensor_lifecycle() {
    std::printf("\n[tensor] quantized tensor lifecycle\n");

    // Populating a quantized tensor used to throw outright.
    auto t = std::make_shared<Tensor>(std::vector<int>{4, 8}, DataType::INT8);
    t->init_random_fp32(-1.0f, 1.0f);
    check(t->size() == 32, "size reflects the shape");

    bool nonzero = false;
    for (size_t i = 0; i < t->int8_bytes(); ++i) if (t->int8_data()[i] != 0) nonzero = true;
    check(nonzero, "init_random_fp32 populates the quantized buffer");

    auto c = t->clone();
    c->dequantize_to_fp32();
    check(c->size() == t->size(), "clone preserves size");

    float max_err = 0.0f;
    for (size_t i = 0; i < t->size(); ++i) {
        max_err = std::max(max_err, std::fabs(c->fp32_data()[i] - t->fp32_data()[i]));
    }
    check(max_err <= t->quant_params().scale * 0.5f + 1e-6f,
          "clone -> dequantize reproduces the staged FP32 data");

    // An INT4 tensor with an odd element count must not gain a phantom element.
    auto t4 = std::make_shared<Tensor>(std::vector<int>{7}, DataType::INT4);
    t4->init_random_fp32(-1.0f, 1.0f);
    t4->dequantize_to_fp32();
    check(t4->size() == 7, "odd-length INT4 tensor keeps its logical size");

    Tensor def;
    check(def.size() == 0 && def.dtype() == DataType::FP32,
          "default-constructed tensor has defined state");
}

// ----------------------------------------------------------------------- model

std::shared_ptr<Model> build_model(const std::vector<std::pair<int, int>>& dims,
                                   bool with_relu) {
    auto model = std::make_shared<Model>();
    model->set_input_shape({1, dims.front().first});
    model->set_output_shape({1, dims.back().second});

    for (size_t i = 0; i < dims.size(); ++i) {
        LayerConfig linear;
        linear.name = "fc" + std::to_string(i + 1);
        linear.type = "linear";
        linear.input_shape = {1, dims[i].first};
        linear.output_shape = {1, dims[i].second};

        auto weight = std::make_shared<Tensor>(
            std::vector<int>{dims[i].second, dims[i].first}, DataType::FP32);
        weight->init_random_fp32(-0.2f, 0.2f);
        auto bias = std::make_shared<Tensor>(
            std::vector<int>{dims[i].second}, DataType::FP32);
        bias->init_random_fp32(-0.05f, 0.05f);

        linear.weights["weight"] = weight;
        linear.bias["bias"] = bias;
        model->add_layer(linear);

        if (with_relu && i + 1 < dims.size()) {
            LayerConfig relu;
            relu.name = "relu" + std::to_string(i + 1);
            relu.type = "relu";
            relu.input_shape = {1, dims[i].second};
            relu.output_shape = {1, dims[i].second};
            model->add_layer(relu);
        }
    }
    return model;
}

void test_model_serialization() {
    std::printf("\n[model] save / load round trip\n");

    auto model = build_model({{16, 8}, {8, 4}}, true);
    const std::string path = "qie_test_model.bin";

    model->save(path);

    auto loaded = std::make_shared<Model>();
    loaded->load(path);

    check(loaded->num_layers() == model->num_layers(), "layer count survives the round trip");
    check(loaded->total_parameters() == model->total_parameters(),
          "parameter count survives the round trip");
    check(loaded->input_shape() == model->input_shape(), "input shape survives");

    float max_err = 0.0f;
    bool shapes_ok = true;
    for (size_t i = 0; i < model->layers().size(); ++i) {
        const auto& a = model->layers()[i];
        const auto& b = loaded->layers()[i];
        if (a.name != b.name || a.type != b.type) shapes_ok = false;
        for (const auto& [key, t] : a.weights) {
            auto it = b.weights.find(key);
            if (it == b.weights.end() || it->second->shape() != t->shape()) {
                shapes_ok = false;
                continue;
            }
            for (size_t e = 0; e < t->size(); ++e) {
                max_err = std::max(max_err,
                                   std::fabs(t->fp32_data()[e] - it->second->fp32_data()[e]));
            }
        }
        for (const auto& [key, t] : a.bias) {
            auto it = b.bias.find(key);
            if (it == b.bias.end() || it->second->size() != t->size()) {
                shapes_ok = false;
                continue;
            }
            for (size_t e = 0; e < t->size(); ++e) {
                max_err = std::max(max_err,
                                   std::fabs(t->fp32_data()[e] - it->second->fp32_data()[e]));
            }
        }
    }
    check(shapes_ok, "every layer's tensors reload with matching names and shapes");
    check(max_err == 0.0f, "weight and bias values are byte-identical after reload");

    // Both models must still infer to the same answer.
    auto input = std::make_shared<Tensor>(std::vector<int>{2, 16}, DataType::FP32);
    input->init_random_fp32(-1.0f, 1.0f);

    InferenceConfig cfg;
    cfg.use_quantization = false;
    InferenceEngine e1(model, cfg), e2(loaded, cfg);
    const auto r1 = e1.infer(input);
    const auto r2 = e2.infer(input);

    float out_err = 0.0f;
    for (size_t i = 0; i < r1.output->size(); ++i) {
        out_err = std::max(out_err,
                           std::fabs(r1.output->fp32_data()[i] - r2.output->fp32_data()[i]));
    }
    check(out_err == 0.0f, "reloaded model produces identical inference output");

    std::remove(path.c_str());

    // A truncated or foreign file must be rejected, not read past the buffer.
    bool threw = false;
    {
        FILE* f = std::fopen("qie_bad.bin", "wb");
        const char junk[] = "not a model file at all";
        std::fwrite(junk, 1, sizeof(junk), f);
        std::fclose(f);
    }
    try {
        Model bad;
        bad.load("qie_bad.bin");
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "a non-model file is rejected instead of parsed");
    std::remove("qie_bad.bin");
}

// ---------------------------------------------------------------------- engine

void test_engine_batching() {
    std::printf("\n[engine] batched inference\n");

    auto model = build_model({{32, 24}, {24, 10}}, true);

    InferenceConfig cfg;
    cfg.use_quantization = false;
    InferenceEngine engine(model, cfg);

    for (int batch : {1, 4, 32}) {
        auto input = std::make_shared<Tensor>(std::vector<int>{batch, 32}, DataType::FP32);
        input->init_random_fp32(-1.0f, 1.0f);

        const auto r = engine.infer(input);

        // The old engine allocated a 1 x out output and then wrote batch x out
        // into it, corrupting the heap for every batch above 1.
        check(r.output->shape() == std::vector<int>({batch, 10}),
              "batch " + std::to_string(batch) + ": output shape tracks the input batch");
        check(r.output->size() == static_cast<size_t>(batch) * 10,
              "batch " + std::to_string(batch) + ": output has batch*out elements");

        // Each row must equal the same row inferred alone.
        auto single = std::make_shared<Tensor>(std::vector<int>{1, 32}, DataType::FP32);
        for (int i = 0; i < 32; ++i) single->fp32_data()[i] = input->fp32_data()[i];
        const auto rs = engine.infer(single);

        float err = 0.0f;
        for (int j = 0; j < 10; ++j) {
            err = std::max(err, std::fabs(r.output->fp32_data()[j] - rs.output->fp32_data()[j]));
        }
        check(err < 1e-5f,
              "batch " + std::to_string(batch) + ": row 0 matches a standalone run");

        const size_t want_ops = static_cast<size_t>(2) * batch * (32 * 24 + 24 * 10);
        check(r.operations == want_ops,
              "batch " + std::to_string(batch) + ": FLOP count scales with batch and features");
    }
}

void test_engine_int8_path() {
    std::printf("\n[engine] INT8 kernel path\n");

    auto model = build_model({{64, 48}, {48, 16}}, true);

    InferenceConfig fp32_cfg;
    fp32_cfg.use_quantization = false;
    InferenceEngine fp32_engine(model, fp32_cfg);

    InferenceConfig int8_cfg;
    int8_cfg.use_quantization = true;
    int8_cfg.compute_dtype = DataType::INT8;
    InferenceEngine int8_engine(model, int8_cfg);

    check(int8_engine.quantized_path_active(), "INT8 config selects the integer path");
    check(!fp32_engine.quantized_path_active(), "FP32 config selects the reference path");

    auto input = std::make_shared<Tensor>(std::vector<int>{8, 64}, DataType::FP32);
    input->init_random_fp32(-1.0f, 1.0f);

    const auto ref = fp32_engine.infer(input);
    const auto q = int8_engine.infer(input);

    check(q.output->shape() == ref.output->shape(), "INT8 path returns the same shape");

    // Quantization is lossy, so agreement is judged relative to the output range.
    float lo = ref.output->fp32_data()[0], hi = ref.output->fp32_data()[0], err = 0.0f;
    for (size_t i = 0; i < ref.output->size(); ++i) {
        const float r = ref.output->fp32_data()[i];
        lo = std::min(lo, r);
        hi = std::max(hi, r);
        err = std::max(err, std::fabs(r - q.output->fp32_data()[i]));
    }
    const float range = std::max(hi - lo, 1e-6f);
    std::printf("        max |INT8 - FP32| = %.5g over an output range of %.5g (%.2f%%)\n",
                err, range, 100.0f * err / range);
    check(err / range < 0.05f, "INT8 output tracks FP32 within 5% of the output range");

    // Repeated calls must be stable: the weight cache has to be reused, not
    // rebuilt differently each time.
    const auto q2 = int8_engine.infer(input);
    float drift = 0.0f;
    for (size_t i = 0; i < q.output->size(); ++i) {
        drift = std::max(drift, std::fabs(q.output->fp32_data()[i] - q2.output->fp32_data()[i]));
    }
    check(drift == 0.0f, "repeated INT8 inference is deterministic (weight cache is stable)");
}

void test_engine_quantized_input() {
    std::printf("\n[engine] quantized input tensor\n");

    auto model = build_model({{32, 16}}, false);
    InferenceConfig cfg;
    cfg.use_quantization = false;
    InferenceEngine engine(model, cfg);

    auto input = std::make_shared<Tensor>(std::vector<int>{2, 32}, DataType::INT8);
    input->init_random_fp32(-1.0f, 1.0f);

    const auto r = engine.infer(input);
    check(r.output->shape() == std::vector<int>({2, 16}),
          "an INT8 input tensor flows through without a null FP32 buffer");
}

void test_norm_layer_is_per_sample() {
    std::printf("\n[engine] layer norm is per sample\n");

    auto model = std::make_shared<Model>();
    model->set_input_shape({1, 8});
    model->set_output_shape({1, 8});
    LayerConfig norm;
    norm.name = "ln";
    norm.type = "norm";
    norm.input_shape = {1, 8};
    norm.output_shape = {1, 8};
    model->add_layer(norm);

    InferenceConfig cfg;
    cfg.use_quantization = false;
    InferenceEngine engine(model, cfg);

    // Two rows with very different offsets and spreads. Normalizing the whole
    // flattened buffer would leave neither row standardized.
    auto input = std::make_shared<Tensor>(std::vector<int>{2, 8}, DataType::FP32);
    for (int i = 0; i < 8; ++i) {
        input->fp32_data()[i] = static_cast<float>(i);
        input->fp32_data()[8 + i] = 1000.0f + static_cast<float>(i) * 50.0f;
    }

    const auto r = engine.infer(input);

    bool ok = true;
    for (int b = 0; b < 2; ++b) {
        double mean = 0.0;
        for (int i = 0; i < 8; ++i) mean += r.output->fp32_data()[b * 8 + i];
        mean /= 8.0;
        double var = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double d = r.output->fp32_data()[b * 8 + i] - mean;
            var += d * d;
        }
        var /= 8.0;
        if (std::fabs(mean) > 1e-3 || std::fabs(var - 1.0) > 1e-2) ok = false;
    }
    check(ok, "each sample is independently standardized to zero mean / unit variance");
}

}  // namespace

int main() {
    std::printf("=== Quantized Inference Engine :: correctness tests ===\n");
    std::printf("AVX2 compiled in: %s\n", AVX2Kernels::avx2_enabled() ? "yes" : "no (scalar fallback)");

    test_int8_roundtrip();
    test_zero_is_representable();
    test_int4_roundtrip_and_length();

    test_matmul_matches_fp32();
    test_matmul_bias_and_per_channel_scales();
    test_relu_zero_point();
    test_gelu_dequant_direction();
    test_softmax_and_layernorm();
    test_batch_norm_channels();

    test_tensor_lifecycle();
    test_model_serialization();

    test_engine_batching();
    test_engine_int8_path();
    test_engine_quantized_input();
    test_norm_layer_is_per_sample();

    std::printf("\n=== %d checks, %d failures ===\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
