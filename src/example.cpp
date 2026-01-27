#include "model.h"
#include "inference_engine.h"
#include "tensor.h"
#include <algorithm>
#include <iostream>
#include <memory>
#include <cmath>

using namespace qie;

int main() {
    std::cout << "=== Quantized Inference Engine Example ===" << std::endl;

    // Create a simple model:
    // Input (1, 128) -> Linear (128, 64) -> ReLU -> Linear (64, 32) -> Output
    auto model = std::make_shared<Model>();
    model->set_input_shape({1, 128});
    model->set_output_shape({1, 32});

    // Layer 1: Linear 128 -> 64
    {
        LayerConfig layer1;
        layer1.name = "fc1";
        layer1.type = "linear";
        layer1.input_shape = {1, 128};
        layer1.output_shape = {1, 64};

        // Initialize weights
        auto weight = std::make_shared<Tensor>(
            std::vector<int>{64, 128}, DataType::FP32
        );
        weight->init_random_fp32(-0.1f, 0.1f);

        auto bias = std::make_shared<Tensor>(
            std::vector<int>{64}, DataType::FP32
        );
        bias->init_random_fp32(-0.01f, 0.01f);

        layer1.weights["weight"] = weight;
        layer1.bias["bias"] = bias;

        model->add_layer(layer1);
    }

    // Layer 2: ReLU
    {
        LayerConfig layer2;
        layer2.name = "relu1";
        layer2.type = "relu";
        layer2.input_shape = {1, 64};
        layer2.output_shape = {1, 64};
        model->add_layer(layer2);
    }

    // Layer 3: Linear 64 -> 32
    {
        LayerConfig layer3;
        layer3.name = "fc2";
        layer3.type = "linear";
        layer3.input_shape = {1, 64};
        layer3.output_shape = {1, 32};

        auto weight = std::make_shared<Tensor>(
            std::vector<int>{32, 64}, DataType::FP32
        );
        weight->init_random_fp32(-0.1f, 0.1f);

        auto bias = std::make_shared<Tensor>(
            std::vector<int>{32}, DataType::FP32
        );
        bias->init_random_fp32(-0.01f, 0.01f);

        layer3.weights["weight"] = weight;
        layer3.bias["bias"] = bias;

        model->add_layer(layer3);
    }

    // Create inference engine
    InferenceConfig config;
    config.use_quantization = false;   // FP32 reference path
    config.use_avx2 = true;

    auto engine = std::make_shared<InferenceEngine>(model, config);

    // Create input tensor
    auto input = std::make_shared<Tensor>(
        std::vector<int>{1, 128}, DataType::FP32
    );
    input->init_random_fp32(-1.0f, 1.0f);

    // Run inference
    std::cout << "\nRunning inference..." << std::endl;
    auto result = engine->infer(input);

    std::cout << "Inference completed!" << std::endl;
    std::cout << "Output shape: ";
    for (int dim : result.output->shape()) {
        std::cout << dim << " ";
    }
    std::cout << std::endl;
    std::cout << "Inference time: " << result.inference_time_ms << " ms" << std::endl;
    std::cout << "Total operations: " << result.operations << " flops" << std::endl;

    // Same model, same input, through the INT8 kernel path.
    InferenceConfig int8_config;
    int8_config.use_quantization = true;
    int8_config.compute_dtype = DataType::INT8;
    auto int8_engine = std::make_shared<InferenceEngine>(model, int8_config);
    auto int8_result = int8_engine->infer(input);

    float max_diff = 0.0f;
    for (size_t i = 0; i < result.output->size(); ++i) {
        max_diff = std::max(max_diff,
            std::fabs(result.output->fp32_data()[i] - int8_result.output->fp32_data()[i]));
    }
    std::cout << "INT8 inference time: " << int8_result.inference_time_ms << " ms" << std::endl;
    std::cout << "Max |INT8 - FP32| difference: " << max_diff << std::endl;

    // Print some output values
    const float* output_data = result.output->fp32_data();
    std::cout << "\nFirst 10 output values: ";
    for (int i = 0; i < std::min(10, (int)result.output->size()); ++i) {
        std::cout << output_data[i] << " ";
    }
    std::cout << std::endl;

    // Profile layers
    std::cout << std::endl;
    engine->profile_layers();

    // Model info
    std::cout << "\n=== Model Info ===" << std::endl;
    std::cout << "Number of layers: " << model->num_layers() << std::endl;
    std::cout << "Total parameters: " << model->total_parameters() << std::endl;

    return 0;
}
