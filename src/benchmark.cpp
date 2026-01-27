// Benchmark: FP32 reference path vs the INT8 kernel path.
//
// The numbers this prints are measured on the machine running it. The previous
// version constructed an "INT8" engine that never reached an integer kernel --
// both configurations executed the identical FP32 scalar loop -- so its speedup
// column was measuring nothing but timer noise.

#include "model.h"
#include "inference_engine.h"
#include "tensor.h"
#include "quantization.h"
#include "avx2_kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

using namespace qie;

namespace {

constexpr int kInputFeatures = 128;

struct BenchmarkResult {
    int batch_size = 0;
    double fp32_time_ms = 0.0;
    double int8_time_ms = 0.0;
    double speedup = 0.0;
    double gflops_fp32 = 0.0;
    double gflops_int8 = 0.0;
    float max_abs_diff = 0.0f;
    float output_range = 0.0f;
};

// Median of repeated runs after a warm-up. A mean over 5 cold runs -- the old
// approach -- is dominated by first-touch page faults and cache warming.
double timed_median(InferenceEngine& engine,
                    const std::shared_ptr<Tensor>& input,
                    int warmup, int runs,
                    std::shared_ptr<Tensor>* last_output) {
    for (int i = 0; i < warmup; ++i) {
        auto r = engine.infer(input);
        if (last_output) *last_output = r.output;
    }

    std::vector<double> samples;
    samples.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        auto r = engine.infer(input);
        samples.push_back(r.inference_time_ms);
        if (last_output) *last_output = r.output;
    }

    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

BenchmarkResult benchmark_inference(const std::shared_ptr<Model>& model, int batch_size) {
    BenchmarkResult result;
    result.batch_size = batch_size;

    auto input = std::make_shared<Tensor>(
        std::vector<int>{batch_size, kInputFeatures}, DataType::FP32);
    input->init_random_fp32(-1.0f, 1.0f);

    InferenceConfig config_fp32;
    config_fp32.use_quantization = false;
    InferenceEngine engine_fp32(model, config_fp32);

    InferenceConfig config_int8;
    config_int8.use_quantization = true;
    config_int8.compute_dtype = DataType::INT8;
    InferenceEngine engine_int8(model, config_int8);

    std::shared_ptr<Tensor> out_fp32, out_int8;
    const int warmup = 3;
    const int runs = 21;

    result.fp32_time_ms = timed_median(engine_fp32, input, warmup, runs, &out_fp32);
    result.int8_time_ms = timed_median(engine_int8, input, warmup, runs, &out_int8);
    result.speedup = result.int8_time_ms > 0.0
        ? result.fp32_time_ms / result.int8_time_ms
        : 0.0;

    const size_t ops = engine_fp32.infer(input).operations;
    result.gflops_fp32 = result.fp32_time_ms > 0.0
        ? static_cast<double>(ops) / (result.fp32_time_ms * 1e6) : 0.0;
    result.gflops_int8 = result.int8_time_ms > 0.0
        ? static_cast<double>(ops) / (result.int8_time_ms * 1e6) : 0.0;

    // A speed number is meaningless without the accuracy it bought.
    float lo = out_fp32->fp32_data()[0], hi = lo;
    for (size_t i = 0; i < out_fp32->size(); ++i) {
        const float r = out_fp32->fp32_data()[i];
        lo = std::min(lo, r);
        hi = std::max(hi, r);
        result.max_abs_diff =
            std::max(result.max_abs_diff, std::fabs(r - out_int8->fp32_data()[i]));
    }
    result.output_range = hi - lo;

    return result;
}

std::shared_ptr<Model> build_model() {
    auto model = std::make_shared<Model>();

    const std::vector<std::pair<int, int>> layer_dims = {
        {kInputFeatures, 512},
        {512, 512},
        {512, 256},
        {256, 10},
    };

    model->set_input_shape({1, layer_dims.front().first});
    model->set_output_shape({1, layer_dims.back().second});

    for (size_t i = 0; i < layer_dims.size(); ++i) {
        LayerConfig linear;
        linear.name = "fc" + std::to_string(i + 1);
        linear.type = "linear";
        linear.input_shape = {1, layer_dims[i].first};
        linear.output_shape = {1, layer_dims[i].second};

        auto weight = std::make_shared<Tensor>(
            std::vector<int>{layer_dims[i].second, layer_dims[i].first}, DataType::FP32);
        weight->init_random_fp32(-0.1f, 0.1f);

        auto bias = std::make_shared<Tensor>(
            std::vector<int>{layer_dims[i].second}, DataType::FP32);
        bias->init_random_fp32(-0.01f, 0.01f);

        linear.weights["weight"] = weight;
        linear.bias["bias"] = bias;
        model->add_layer(linear);

        if (i + 1 < layer_dims.size()) {
            LayerConfig relu;
            relu.name = "relu" + std::to_string(i + 1);
            relu.type = "relu";
            relu.input_shape = {1, layer_dims[i].second};
            relu.output_shape = {1, layer_dims[i].second};
            model->add_layer(relu);
        }
    }

    return model;
}

}  // namespace

int main() {
    std::cout << "=== Quantized Inference Engine Benchmark ===" << std::endl;
    std::cout << "AVX2 compiled in: "
              << (AVX2Kernels::avx2_enabled() ? "yes" : "no (scalar fallback)") << std::endl;
    std::cout << "All figures below are measured on this machine, now." << std::endl;

    auto model = build_model();

    std::cout << "\nModel Configuration:" << std::endl;
    std::cout << "  Layers: " << model->num_layers() << std::endl;
    std::cout << "  Total Parameters: " << model->total_parameters() << std::endl;

    std::cout << "\n=== Latency (median of 21 runs after 3 warm-up runs) ===" << std::endl;
    std::cout << std::left
              << std::setw(8)  << "Batch"
              << std::setw(12) << "FP32 (ms)"
              << std::setw(12) << "INT8 (ms)"
              << std::setw(10) << "Speedup"
              << std::setw(15) << "FP32 GFLOP/s"
              << std::setw(15) << "INT8 GOP/s"
              << std::setw(16) << "Max err (%range)"
              << std::endl;
    std::cout << std::string(91, '-') << std::endl;

    for (int batch_size : {1, 4, 8, 16, 32}) {
        const auto r = benchmark_inference(model, batch_size);
        const double err_pct = r.output_range > 0.0f
            ? 100.0 * r.max_abs_diff / r.output_range : 0.0;

        std::cout << std::left << std::fixed
                  << std::setw(8)  << r.batch_size
                  << std::setw(12) << std::setprecision(3) << r.fp32_time_ms
                  << std::setw(12) << std::setprecision(3) << r.int8_time_ms
                  << std::setw(10) << (std::to_string(r.speedup).substr(0, 4) + "x")
                  << std::setw(15) << std::setprecision(2) << r.gflops_fp32
                  << std::setw(15) << std::setprecision(2) << r.gflops_int8
                  << std::setw(16) << std::setprecision(3) << err_pct
                  << std::endl;
    }

    std::cout << "\n=== Weight Quantization Statistics ===" << std::endl;
    for (const auto& layer : model->layers()) {
        if (layer.type != "linear" || !layer.weights.count("weight")) continue;

        auto weight_tensor = layer.weights.at("weight");
        const std::vector<float> weights(
            weight_tensor->fp32_data(), weight_tensor->fp32_data() + weight_tensor->size());

        QuantizationParams params;
        const auto quantized = Quantizer::quantize_int8(weights, params);
        const auto restored = Quantizer::dequantize_int8(quantized, params);

        float max_err = 0.0f;
        for (size_t i = 0; i < weights.size(); ++i) {
            max_err = std::max(max_err, std::fabs(weights[i] - restored[i]));
        }

        std::cout << "Layer: " << layer.name << std::endl;
        std::cout << "  Scale: " << params.scale
                  << "  Zero Point: " << params.zero_point << std::endl;
        std::cout << "  Size: " << weights.size() * sizeof(float) << " B -> "
                  << quantized.size() * sizeof(int8_t) << " B ("
                  << std::setprecision(1)
                  << static_cast<float>(weights.size() * sizeof(float)) /
                     static_cast<float>(quantized.size())
                  << "x compression)" << std::endl;
        std::cout << "  Max round-trip error: " << std::setprecision(6) << max_err
                  << " (half a step = " << params.scale * 0.5f << ")" << std::endl;
    }

    return 0;
}
