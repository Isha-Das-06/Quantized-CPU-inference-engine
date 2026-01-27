#pragma once

#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include "tensor.h"

namespace qie {

struct LayerConfig {
    std::string name;
    std::string type;  // "linear", "conv2d", "norm", etc.
    std::vector<int> input_shape;
    std::vector<int> output_shape;
    std::unordered_map<std::string, std::shared_ptr<Tensor>> weights;
    std::unordered_map<std::string, std::shared_ptr<Tensor>> bias;
};

class Model {
public:
    Model() = default;

    // Add layer to model
    void add_layer(const LayerConfig& config);

    // Get layer configuration
    const LayerConfig& get_layer(const std::string& name) const;

    // Get all layers
    const std::vector<LayerConfig>& layers() const { return layers_; }

    // Set input/output shapes
    void set_input_shape(const std::vector<int>& shape) { input_shape_ = shape; }
    void set_output_shape(const std::vector<int>& shape) { output_shape_ = shape; }

    const std::vector<int>& input_shape() const { return input_shape_; }
    const std::vector<int>& output_shape() const { return output_shape_; }

    // Save model to binary format
    void save(const std::string& filepath) const;

    // Load model from binary format
    void load(const std::string& filepath);

    // Get model info
    size_t num_layers() const { return layers_.size(); }
    size_t total_parameters() const;

private:
    std::vector<LayerConfig> layers_;
    std::vector<int> input_shape_;
    std::vector<int> output_shape_;
};

}  // namespace qie
