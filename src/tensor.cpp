#include "tensor.h"

#include <random>
#include <cmath>
#include <stdexcept>

namespace qie {

void Tensor::init_random_fp32(float min_val, float max_val) {
    ensure_fp32_storage();

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(min_val, max_val);

    for (size_t i = 0; i < data_fp32_.size(); ++i) {
        data_fp32_[i] = dis(gen);
    }

    // Previously this threw for anything but FP32, which made it impossible to
    // populate a quantized tensor through the documented workflow.
    if (dtype_ != DataType::FP32) {
        quantize_from_fp32();
    }
}

void Tensor::quantize_from_fp32() {
    if (dtype_ == DataType::FP32) {
        return;  // nothing to do; the staging buffer is the storage
    }

    ensure_fp32_storage();

    if (dtype_ == DataType::INT8) {
        data_int8_ = Quantizer::quantize_int8(data_fp32_, quant_params_);
    } else if (dtype_ == DataType::INT4) {
        data_int8_ = Quantizer::quantize_int4(data_fp32_, quant_params_);
    }
}

void Tensor::dequantize_to_fp32() {
    if (dtype_ == DataType::FP32) {
        return;  // already FP32
    }

    if (dtype_ == DataType::INT8) {
        data_fp32_ = Quantizer::dequantize_int8(data_int8_, quant_params_);
    } else if (dtype_ == DataType::INT4) {
        // Pass the logical element count: an odd-length INT4 tensor occupies a
        // whole trailing byte, so the packed size alone would yield one extra
        // element and leave data_fp32_ the wrong length.
        data_fp32_ = Quantizer::dequantize_int4(data_int8_, quant_params_, total_size_);
    }

    data_fp32_.resize(total_size_);
}

std::shared_ptr<Tensor> Tensor::clone() const {
    auto cloned = std::make_shared<Tensor>(shape_, dtype_);
    cloned->quant_params_ = quant_params_;

    // Copy both buffers. Copying only the one matching dtype_ used to silently
    // drop a dequantized staging buffer that a caller had just populated.
    cloned->data_fp32_ = data_fp32_;
    cloned->data_int8_ = data_int8_;

    return cloned;
}

}  // namespace qie
