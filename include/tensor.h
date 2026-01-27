#pragma once

#include <vector>
#include <cstdint>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include "quantization.h"

namespace qie {

enum class DataType {
    FP32,
    INT8,
    INT4,
};

// A tensor owns one quantized buffer and, on demand, an FP32 staging buffer.
//
// The staging buffer is what quantize_from_fp32/dequantize_to_fp32 convert
// between. It is allocated lazily so that a quantized tensor does not pay for
// FP32 storage it never uses -- allocating it eagerly would throw away the whole
// point of quantizing.
class Tensor {
public:
    Tensor() = default;

    Tensor(const std::vector<int>& shape, DataType dtype)
        : shape_(shape), dtype_(dtype) {
        size_t total_size = 1;
        for (int dim : shape) {
            if (dim < 0) {
                throw std::invalid_argument("Tensor: negative dimension");
            }
            total_size *= static_cast<size_t>(dim);
        }
        total_size_ = shape.empty() ? 0 : total_size;

        if (dtype == DataType::FP32) {
            data_fp32_.resize(total_size_);
        } else if (dtype == DataType::INT8) {
            data_int8_.resize(total_size_);
        } else if (dtype == DataType::INT4) {
            data_int8_.resize((total_size_ + 1) / 2);
        }
    }

    // Accessors
    const std::vector<int>& shape() const { return shape_; }
    DataType dtype() const { return dtype_; }
    size_t size() const { return total_size_; }

    // Number of rows / columns for the 2D (batch, features) views the engine
    // uses. batch() is 1 for a rank-1 tensor.
    int batch() const { return shape_.size() >= 2 ? shape_[0] : 1; }
    int features() const { return shape_.empty() ? 0 : shape_.back(); }

    // Materializes the FP32 staging buffer if it is not present yet.
    float* fp32_data() {
        ensure_fp32_storage();
        return data_fp32_.data();
    }
    const float* fp32_data() const { return data_fp32_.data(); }
    bool has_fp32_data() const { return !data_fp32_.empty(); }

    int8_t* int8_data() { return data_int8_.data(); }
    const int8_t* int8_data() const { return data_int8_.data(); }
    size_t int8_bytes() const { return data_int8_.size(); }

    // Quantization params
    const QuantizationParams& quant_params() const { return quant_params_; }
    QuantizationParams& quant_params() { return quant_params_; }

    // Fill the FP32 staging buffer with uniform noise. For a quantized tensor
    // this also quantizes, so the tensor is immediately usable.
    void init_random_fp32(float min_val = -1.0f, float max_val = 1.0f);

    // FP32 staging buffer -> quantized storage.
    void quantize_from_fp32();

    // Quantized storage -> FP32 staging buffer.
    void dequantize_to_fp32();

    // Clone tensor (both buffers, shape, dtype and quantization params).
    std::shared_ptr<Tensor> clone() const;

private:
    void ensure_fp32_storage() {
        if (data_fp32_.size() != total_size_) {
            data_fp32_.resize(total_size_);
        }
    }

    std::vector<int> shape_;
    DataType dtype_ = DataType::FP32;
    size_t total_size_ = 0;

    std::vector<float> data_fp32_;
    std::vector<int8_t> data_int8_;
    QuantizationParams quant_params_;
};

}  // namespace qie
