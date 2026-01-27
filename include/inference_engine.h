#pragma once

#include "model.h"
#include "tensor.h"
#include <memory>
#include <chrono>
#include <string>
#include <unordered_map>
#include <vector>

namespace qie {

struct InferenceConfig {
    // When true (and compute_dtype is INT8) linear layers run through the
    // integer kernel instead of the FP32 reference path.
    bool use_quantization = true;
    // INT4 has no compute kernel yet, so anything other than INT8 runs the FP32
    // reference path regardless of use_quantization.
    DataType compute_dtype = DataType::INT8;

    // Retained for source compatibility, but AVX2 selection happens at compile
    // time via __AVX2__ -- there is only one kernel body, so this cannot switch
    // it at runtime. Query AVX2Kernels::avx2_enabled() for what was built.
    bool use_avx2 = true;
};

struct InferenceResult {
    std::shared_ptr<Tensor> output;
    double inference_time_ms = 0.0;
    // Multiply-accumulate operations counted as 2 flops each, summed over the
    // linear layers and scaled by the actual batch size.
    size_t operations = 0;
};

class InferenceEngine {
public:
    InferenceEngine(const std::shared_ptr<Model>& model, const InferenceConfig& config = {});

    // Run inference
    InferenceResult infer(const std::shared_ptr<Tensor>& input);

    // Run inference with batching
    std::vector<InferenceResult> infer_batch(const std::vector<std::shared_ptr<Tensor>>& inputs);

    // Get/set config
    const InferenceConfig& config() const { return config_; }
    void set_config(const InferenceConfig& config) {
        config_ = config;
        weight_cache_.clear();
    }

    // Get model
    const std::shared_ptr<Model>& model() const { return model_; }

    // Profile inference
    void profile_layers();

    // True when the INT8 kernel path is actually in use for linear layers.
    bool quantized_path_active() const;

private:
    // Weight matrix quantized once and reused across calls. Re-quantizing on
    // every infer() would cost more than the matmul it feeds.
    struct QuantizedWeights {
        // (out_features x in_features): B already transposed for the kernel, so
        // the repack happens once per layer rather than once per infer() call.
        std::vector<int8_t> bt_packed;
        std::vector<float> scale_b;     // one scale per output channel
        int in_features = 0;
        int out_features = 0;
    };

    std::shared_ptr<Model> model_;
    InferenceConfig config_;
    std::unordered_map<std::string, QuantizedWeights> weight_cache_;

    const QuantizedWeights& quantized_weights(const LayerConfig& layer);

    // Internal inference implementation
    std::shared_ptr<Tensor> forward(const std::shared_ptr<Tensor>& input);

    // Layer execution
    std::shared_ptr<Tensor> execute_layer(
        const LayerConfig& layer,
        const std::shared_ptr<Tensor>& input
    );

    // Layer-specific implementations
    std::shared_ptr<Tensor> linear_layer(
        const LayerConfig& layer,
        const std::shared_ptr<Tensor>& input
    );

    std::shared_ptr<Tensor> linear_layer_fp32(
        const LayerConfig& layer,
        const std::shared_ptr<Tensor>& input
    );

    std::shared_ptr<Tensor> linear_layer_int8(
        const LayerConfig& layer,
        const std::shared_ptr<Tensor>& input
    );

    std::shared_ptr<Tensor> activation_layer(
        const LayerConfig& layer,
        const std::shared_ptr<Tensor>& input
    );

    std::shared_ptr<Tensor> norm_layer(
        const LayerConfig& layer,
        const std::shared_ptr<Tensor>& input
    );
};

}  // namespace qie
