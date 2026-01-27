#include "model.h"

#include <fstream>
#include <stdexcept>
#include <limits>

namespace qie {
namespace {

// Serialized format. Every buffer is preceded by its own length, so reading
// never has to reconstruct a size from shape metadata.
//
// The previous format wrote raw weight bytes with no length and then, on load,
// recomputed the element count as product(input_shape) * product(output_shape)
// while allocating a tensor of only product(input_shape) -- a heap overflow on
// every model with a weight tensor. Bias had the mirror-image bug: it was
// written with `size()` elements but read back with `output_shape[0]`, which is
// the batch dimension, so the stream desynchronized after the first layer.
constexpr uint32_t kMagic   = 0x51494501u;  // "QIE\x01"
constexpr uint32_t kVersion = 2u;

// Guard against a corrupt or hostile length field allocating gigabytes.
constexpr uint64_t kMaxElements = 1ull << 32;

template <typename T>
void write_pod(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
T read_pod(std::ifstream& f) {
    T v{};
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!f) throw std::runtime_error("Model: unexpected end of file");
    return v;
}

void write_string(std::ofstream& f, const std::string& s) {
    write_pod<uint32_t>(f, static_cast<uint32_t>(s.size()));
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

std::string read_string(std::ifstream& f) {
    const uint32_t len = read_pod<uint32_t>(f);
    if (len > (1u << 20)) throw std::runtime_error("Model: implausible string length");
    std::string s(len, '\0');
    if (len) {
        f.read(&s[0], static_cast<std::streamsize>(len));
        if (!f) throw std::runtime_error("Model: unexpected end of file");
    }
    return s;
}

void write_shape(std::ofstream& f, const std::vector<int>& shape) {
    write_pod<uint32_t>(f, static_cast<uint32_t>(shape.size()));
    for (int dim : shape) write_pod<int32_t>(f, static_cast<int32_t>(dim));
}

std::vector<int> read_shape(std::ifstream& f) {
    const uint32_t rank = read_pod<uint32_t>(f);
    if (rank > 16) throw std::runtime_error("Model: implausible tensor rank");
    std::vector<int> shape(rank);
    for (uint32_t i = 0; i < rank; ++i) {
        const int32_t dim = read_pod<int32_t>(f);
        if (dim < 0) throw std::runtime_error("Model: negative dimension");
        shape[i] = dim;
    }
    return shape;
}

// A tensor is stored as: shape, dtype, quant params, explicit element count,
// then the payload. Quantized tensors keep their integer payload rather than
// being silently written out as (usually empty) FP32.
void write_tensor(std::ofstream& f, const Tensor& t) {
    write_shape(f, t.shape());
    write_pod<uint8_t>(f, static_cast<uint8_t>(t.dtype()));
    write_pod<float>(f, t.quant_params().scale);
    write_pod<int32_t>(f, t.quant_params().zero_point);

    if (t.dtype() == DataType::FP32) {
        const uint64_t count = t.size();
        write_pod<uint64_t>(f, count);
        f.write(reinterpret_cast<const char*>(t.fp32_data()),
                static_cast<std::streamsize>(count * sizeof(float)));
    } else {
        const uint64_t bytes = t.int8_bytes();
        write_pod<uint64_t>(f, bytes);
        f.write(reinterpret_cast<const char*>(t.int8_data()),
                static_cast<std::streamsize>(bytes));
    }
}

std::shared_ptr<Tensor> read_tensor(std::ifstream& f) {
    const std::vector<int> shape = read_shape(f);
    const uint8_t dtype_raw = read_pod<uint8_t>(f);
    if (dtype_raw > static_cast<uint8_t>(DataType::INT4)) {
        throw std::runtime_error("Model: unknown data type in file");
    }
    const DataType dtype = static_cast<DataType>(dtype_raw);

    auto tensor = std::make_shared<Tensor>(shape, dtype);
    tensor->quant_params().scale = read_pod<float>(f);
    tensor->quant_params().zero_point = read_pod<int32_t>(f);

    const uint64_t count = read_pod<uint64_t>(f);
    if (count > kMaxElements) throw std::runtime_error("Model: implausible tensor size");

    // The declared count must match what the shape allocated. Without this the
    // read below would write past the end of the tensor buffer.
    const uint64_t expected =
        (dtype == DataType::FP32) ? tensor->size() : tensor->int8_bytes();
    if (count != expected) {
        throw std::runtime_error("Model: tensor payload size does not match its shape");
    }

    if (count == 0) return tensor;

    if (dtype == DataType::FP32) {
        f.read(reinterpret_cast<char*>(tensor->fp32_data()),
               static_cast<std::streamsize>(count * sizeof(float)));
    } else {
        f.read(reinterpret_cast<char*>(tensor->int8_data()),
               static_cast<std::streamsize>(count));
    }
    if (!f) throw std::runtime_error("Model: unexpected end of file");

    return tensor;
}

void write_tensor_map(
    std::ofstream& f,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>& m
) {
    write_pod<uint32_t>(f, static_cast<uint32_t>(m.size()));
    for (const auto& [key, tensor] : m) {
        write_string(f, key);
        write_tensor(f, *tensor);
    }
}

void read_tensor_map(
    std::ifstream& f,
    std::unordered_map<std::string, std::shared_ptr<Tensor>>& m
) {
    const uint32_t count = read_pod<uint32_t>(f);
    if (count > (1u << 16)) throw std::runtime_error("Model: implausible tensor count");
    for (uint32_t i = 0; i < count; ++i) {
        std::string key = read_string(f);
        m[key] = read_tensor(f);
    }
}

}  // namespace

void Model::add_layer(const LayerConfig& config) {
    layers_.push_back(config);
}

const LayerConfig& Model::get_layer(const std::string& name) const {
    for (const auto& layer : layers_) {
        if (layer.name == name) {
            return layer;
        }
    }
    throw std::runtime_error("Layer not found: " + name);
}

size_t Model::total_parameters() const {
    size_t total = 0;
    for (const auto& layer : layers_) {
        for (const auto& [_, tensor] : layer.weights) {
            total += tensor->size();
        }
        for (const auto& [_, tensor] : layer.bias) {
            total += tensor->size();
        }
    }
    return total;
}

void Model::save(const std::string& filepath) const {
    std::ofstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file for writing: " + filepath);
    }

    write_pod<uint32_t>(file, kMagic);
    write_pod<uint32_t>(file, kVersion);

    write_shape(file, input_shape_);
    write_shape(file, output_shape_);

    write_pod<uint32_t>(file, static_cast<uint32_t>(layers_.size()));
    for (const auto& layer : layers_) {
        write_string(file, layer.name);
        write_string(file, layer.type);
        write_shape(file, layer.input_shape);
        write_shape(file, layer.output_shape);
        write_tensor_map(file, layer.weights);
        write_tensor_map(file, layer.bias);
    }

    file.flush();
    if (!file) {
        throw std::runtime_error("Model: write failed for " + filepath);
    }
}

void Model::load(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file for reading: " + filepath);
    }

    if (read_pod<uint32_t>(file) != kMagic) {
        throw std::runtime_error("Model: not a QIE model file: " + filepath);
    }
    const uint32_t version = read_pod<uint32_t>(file);
    if (version != kVersion) {
        throw std::runtime_error("Model: unsupported file version");
    }

    // Only commit to the members once the whole file parses, so a failed load
    // leaves the model untouched rather than half-populated.
    std::vector<int> input_shape = read_shape(file);
    std::vector<int> output_shape = read_shape(file);

    const uint32_t num_layers = read_pod<uint32_t>(file);
    if (num_layers > (1u << 20)) throw std::runtime_error("Model: implausible layer count");

    std::vector<LayerConfig> layers;
    layers.reserve(num_layers);

    for (uint32_t i = 0; i < num_layers; ++i) {
        LayerConfig config;
        config.name = read_string(file);
        config.type = read_string(file);
        config.input_shape = read_shape(file);
        config.output_shape = read_shape(file);
        read_tensor_map(file, config.weights);
        read_tensor_map(file, config.bias);
        layers.push_back(std::move(config));
    }

    layers_ = std::move(layers);
    input_shape_ = std::move(input_shape);
    output_shape_ = std::move(output_shape);
}

}  // namespace qie
