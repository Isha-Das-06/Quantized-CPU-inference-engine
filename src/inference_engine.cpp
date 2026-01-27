#include "inference_engine.h"
#include "avx2_kernels.h"
#include "quantization.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace qie {
namespace {

// An FP32 view of a tensor, dequantizing into a temporary only when needed.
std::shared_ptr<Tensor> as_fp32(const std::shared_ptr<Tensor>& t) {
    if (t->dtype() == DataType::FP32) return t;
    auto copy = t->clone();
    copy->dequantize_to_fp32();
    return copy;
}

}  // namespace

InferenceEngine::InferenceEngine(
    const std::shared_ptr<Model>& model,
    const InferenceConfig& config
) : model_(model), config_(config) {
    if (!model_) throw std::invalid_argument("InferenceEngine: null model");
}

bool InferenceEngine::quantized_path_active() const {
    return config_.use_quantization && config_.compute_dtype == DataType::INT8;
}

InferenceResult InferenceEngine::infer(const std::shared_ptr<Tensor>& input) {
    if (!input) throw std::invalid_argument("InferenceEngine: null input tensor");

    const auto start = std::chrono::high_resolution_clock::now();
    auto output = forward(input);
    const auto end = std::chrono::high_resolution_clock::now();
    const std::chrono::duration<double, std::milli> elapsed = end - start;

    // FLOPs are 2 * batch * in_features * out_features per linear layer. The old
    // count multiplied the two shapes' leading dimensions, which are both the
    // batch axis, so every model reported a constant 2 flops per layer.
    const int batch = input->batch();
    size_t ops = 0;
    for (const auto& layer : model_->layers()) {
        if (layer.type != "linear") continue;
        if (layer.input_shape.empty() || layer.output_shape.empty()) continue;
        ops += static_cast<size_t>(2) * static_cast<size_t>(batch) *
               static_cast<size_t>(layer.input_shape.back()) *
               static_cast<size_t>(layer.output_shape.back());
    }

    return InferenceResult{output, elapsed.count(), ops};
}

std::vector<InferenceResult> InferenceEngine::infer_batch(
    const std::vector<std::shared_ptr<Tensor>>& inputs
) {
    std::vector<InferenceResult> results;
    results.reserve(inputs.size());
    for (const auto& input : inputs) {
        results.push_back(infer(input));
    }
    return results;
}

std::shared_ptr<Tensor> InferenceEngine::forward(const std::shared_ptr<Tensor>& input) {
    auto current = input;
    for (const auto& layer : model_->layers()) {
        current = execute_layer(layer, current);
    }
    return current;
}

std::shared_ptr<Tensor> InferenceEngine::execute_layer(
    const LayerConfig& layer,
    const std::shared_ptr<Tensor>& input
) {
    if (layer.type == "linear") {
        return linear_layer(layer, input);
    } else if (layer.type == "relu" || layer.type == "gelu") {
        return activation_layer(layer, input);
    } else if (layer.type == "norm") {
        return norm_layer(layer, input);
    }

    throw std::runtime_error("Unknown layer type: " + layer.type);
}

const InferenceEngine::QuantizedWeights&
InferenceEngine::quantized_weights(const LayerConfig& layer) {
    auto it = weight_cache_.find(layer.name);
    if (it != weight_cache_.end()) return it->second;

    const auto& weights = layer.weights.at("weight");
    const auto& shape = weights->shape();
    if (shape.size() != 2) {
        throw std::runtime_error("Linear layer weight must be 2-D: " + layer.name);
    }
    const int out_features = shape[0];
    const int in_features = shape[1];

    auto weights_fp32 = as_fp32(weights);
    const float* w = weights_fp32->fp32_data();

    QuantizedWeights qw;
    qw.in_features = in_features;
    qw.out_features = out_features;
    qw.scale_b.resize(out_features);
    // Stored transposed as (out x in), the layout matmul_int8_bt consumes.
    qw.bt_packed.assign(static_cast<size_t>(out_features) * in_features, 0);

    // Per-output-channel quantization: each row of the weight matrix gets its
    // own scale. Collapsing these onto channel 0 (as the old dequant step did)
    // hands every channel the wrong scale whenever the rows differ in range.
    //
    // Symmetric, so the kernel can multiply raw codes without a zero-point
    // cross term.
    std::vector<float> row(in_features);
    for (int o = 0; o < out_features; ++o) {
        const float* w_row = w + static_cast<size_t>(o) * in_features;
        row.assign(w_row, w_row + in_features);

        QuantizationParams params;
        const std::vector<int8_t> q = Quantizer::quantize_int8_symmetric(row, params);

        for (int i = 0; i < in_features; ++i) {
            qw.bt_packed[static_cast<size_t>(o) * in_features + i] = q[i];
        }
        qw.scale_b[o] = params.scale;
    }

    return weight_cache_.emplace(layer.name, std::move(qw)).first->second;
}

std::shared_ptr<Tensor> InferenceEngine::linear_layer(
    const LayerConfig& layer,
    const std::shared_ptr<Tensor>& input
) {
    if (quantized_path_active()) {
        return linear_layer_int8(layer, input);
    }
    return linear_layer_fp32(layer, input);
}

std::shared_ptr<Tensor> InferenceEngine::linear_layer_fp32(
    const LayerConfig& layer,
    const std::shared_ptr<Tensor>& input
) {
    const auto& weights = layer.weights.at("weight");
    const auto& bias = layer.bias.at("bias");

    auto input_fp32 = as_fp32(input);
    const int batch_size = input_fp32->batch();
    const int input_size = input_fp32->features();
    const int output_size = weights->shape()[0];

    if (input_size != weights->shape()[1]) {
        throw std::runtime_error("Linear layer input size mismatch: " + layer.name);
    }

    // The output must be sized from the *actual* batch, not from
    // layer.output_shape, whose leading dimension is a fixed 1. Allocating
    // 1 x out and then writing batch x out overflowed the heap for every batch
    // size above 1 -- which is exactly what the benchmark exercised.
    auto output = std::make_shared<Tensor>(
        std::vector<int>{batch_size, output_size}, DataType::FP32);

    auto weights_fp32 = as_fp32(weights);
    auto bias_fp32 = as_fp32(bias);

    const float* in_data = input_fp32->fp32_data();
    const float* weight_data = weights_fp32->fp32_data();
    const float* bias_data = bias_fp32->fp32_data();
    float* out_data = output->fp32_data();

    // C = A * W^T + bias
    for (int b = 0; b < batch_size; ++b) {
        for (int o = 0; o < output_size; ++o) {
            float sum = bias_data[o];
            const float* w_row = weight_data + static_cast<size_t>(o) * input_size;
            const float* a_row = in_data + static_cast<size_t>(b) * input_size;
            for (int i = 0; i < input_size; ++i) {
                sum += a_row[i] * w_row[i];
            }
            out_data[static_cast<size_t>(b) * output_size + o] = sum;
        }
    }

    return output;
}

std::shared_ptr<Tensor> InferenceEngine::linear_layer_int8(
    const LayerConfig& layer,
    const std::shared_ptr<Tensor>& input
) {
    const QuantizedWeights& qw = quantized_weights(layer);
    const auto& bias = layer.bias.at("bias");

    auto input_fp32 = as_fp32(input);
    const int batch_size = input_fp32->batch();
    const int input_size = input_fp32->features();
    const int output_size = qw.out_features;

    if (input_size != qw.in_features) {
        throw std::runtime_error("Linear layer input size mismatch: " + layer.name);
    }

    // Activations are quantized symmetrically per tensor, matching the weights.
    // Quantizing asymmetrically and re-centering afterwards silently destroys
    // half the range of any non-negative tensor -- i.e. every post-ReLU
    // activation in the network.
    std::vector<float> act(input_fp32->fp32_data(),
                           input_fp32->fp32_data() + static_cast<size_t>(batch_size) * input_size);
    QuantizationParams act_params;
    const std::vector<int8_t> a_q = Quantizer::quantize_int8_symmetric(act, act_params);
    const float scale_a = act_params.scale;

    // scale_C is the output quantum. Using the smallest per-channel product
    // means every channel is scaled up by >= 1, so requantization never loses
    // resolution relative to the raw integer accumulator.
    float min_scale_b = qw.scale_b.empty() ? 1.0f : qw.scale_b[0];
    for (float s : qw.scale_b) min_scale_b = std::min(min_scale_b, s);
    const float scale_c = scale_a * min_scale_b;

    // Bias lives in the A*B integer product domain, so it is divided by that
    // channel's combined scale before being handed to the kernel.
    auto bias_fp32 = as_fp32(bias);
    const float* bias_data = bias_fp32->fp32_data();
    std::vector<int32_t> bias_int(output_size);
    for (int o = 0; o < output_size; ++o) {
        const float denom = scale_a * qw.scale_b[o];
        bias_int[o] = denom > 0.0f
            ? static_cast<int32_t>(std::lround(bias_data[o] / denom))
            : 0;
    }

    std::vector<int32_t> acc(static_cast<size_t>(batch_size) * output_size);
    AVX2Kernels::matmul_int8_bt(
        a_q.data(), qw.bt_packed.data(), acc.data(),
        batch_size, input_size, output_size,
        &scale_a, 1,
        qw.scale_b.data(), static_cast<int>(qw.scale_b.size()),
        scale_c,
        bias_int.data());

    auto output = std::make_shared<Tensor>(
        std::vector<int>{batch_size, output_size}, DataType::FP32);
    float* out_data = output->fp32_data();
    for (size_t i = 0; i < acc.size(); ++i) {
        out_data[i] = static_cast<float>(acc[i]) * scale_c;
    }

    return output;
}

std::shared_ptr<Tensor> InferenceEngine::activation_layer(
    const LayerConfig& layer,
    const std::shared_ptr<Tensor>& input
) {
    // Materialize FP32 before touching fp32_data(): for a quantized input the
    // staging buffer would otherwise be empty and the writes would land on a
    // null pointer.
    auto output = as_fp32(input)->clone();
    float* data = output->fp32_data();
    const int size = static_cast<int>(output->size());

    if (layer.type == "relu") {
        AVX2Kernels::relu_fp32(data, size);
    } else if (layer.type == "gelu") {
        AVX2Kernels::gelu_fp32(data, size);
    }

    return output;
}

std::shared_ptr<Tensor> InferenceEngine::norm_layer(
    const LayerConfig& layer,
    const std::shared_ptr<Tensor>& input
) {
    (void)layer;
    auto output = as_fp32(input)->clone();

    // Layer norm is defined over the feature axis of each sample. Normalizing
    // the whole flattened buffer at once mixed statistics across the batch, so
    // a sample's output depended on its neighbours.
    const int batch = output->batch();
    const int features = output->features();
    float* data = output->fp32_data();
    for (int b = 0; b < batch; ++b) {
        AVX2Kernels::layer_norm_fp32(data + static_cast<size_t>(b) * features, features);
    }

    return output;
}

void InferenceEngine::profile_layers() {
    std::cout << "\n=== Layer Profiling ===" << std::endl;
    std::cout << "  linear path: "
              << (quantized_path_active() ? "INT8 kernel" : "FP32 reference")
              << ", AVX2 compiled in: " << (AVX2Kernels::avx2_enabled() ? "yes" : "no")
              << std::endl;

    auto input = std::make_shared<Tensor>(model_->input_shape(), DataType::FP32);
    input->init_random_fp32(-1.0f, 1.0f);

    auto current = std::static_pointer_cast<Tensor>(input);

    for (const auto& layer : model_->layers()) {
        const auto start = std::chrono::high_resolution_clock::now();
        current = execute_layer(layer, current);
        const auto end = std::chrono::high_resolution_clock::now();
        const std::chrono::duration<double, std::milli> elapsed = end - start;

        std::cout << "Layer: " << layer.name << " (" << layer.type << ")"
                  << " - Time: " << elapsed.count() << "ms" << std::endl;
    }
}

}  // namespace qie
