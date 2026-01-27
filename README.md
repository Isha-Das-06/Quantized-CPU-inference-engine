# Quantized CPU Inference Engine

An INT8/INT4 quantized neural network inference engine in C++17 with AVX2 SIMD kernels
and a scalar fallback, plus a correctness suite covering the quantization math, the
kernels, serialization, and the engine.

## Overview

The engine runs small feed-forward models on the CPU through either an FP32 reference
path or an INT8 integer path. The INT8 path quantizes weights per output channel,
quantizes activations per tensor, and evaluates the matrix product with AVX2
integer multiply-accumulate instructions.

### Key Features

- **INT8 & INT4 quantization** with affine (asymmetric) and symmetric mappings
- **AVX2 kernels** for the INT8 matmul, ReLU, softmax, layer norm and batch norm,
  each with a scalar fallback selected at compile time
- **FP32/INT8/INT4 tensors** with lazy FP32 staging so a quantized tensor does not
  pay for FP32 storage it never uses
- **Layer abstraction** for Linear, ReLU, GELU and Norm layers
- **Versioned binary model format** with explicit per-tensor sizes and dtypes
- **Benchmark and correctness suites** that measure rather than assert

## Architecture

### 1. Quantization (`include/quantization.h`, `src/quantization.cpp`)

**Affine (asymmetric) quantization**, used for weights and general tensors:

```
quantize:   q = clip(round(x / scale) + zero_point, qmin, qmax)
dequantize: x = (q - zero_point) * scale

scale      = (max_val - min_val) / (qmax - qmin)
zero_point = clip(round(qmin - min_val / scale), qmin, qmax)
```

The `qmin` term in `zero_point` is load-bearing. Without it the zero point is pinned
near the top of the integer range and every positive value saturates: on data spanning
`[-1, 1]` that turns a round-trip error of `scale/2` (0.0039) into an error of 1.0.
The observed range is also widened to include 0.0 so that real zero is exactly
representable.

**Symmetric quantization** (`quantize_int8_symmetric`), used on both operands of the
integer matmul:

```
scale = max|x| / 127,  zero_point = 0
```

The integer kernel multiplies raw codes, so any nonzero zero point would leak a cross
term into every dot product. Re-centering asymmetric codes afterwards does not work
either — for a non-negative tensor (anything downstream of a ReLU) the shifted codes
run to +255 and clamp at 127, discarding half the range.

**INT4** packs two nibbles per byte. Because a byte always holds two nibbles, the
logical element count cannot be recovered from the packed size alone, so
`dequantize_int4` takes an explicit `count`.

### 2. AVX2 Kernels (`include/avx2_kernels.h`, `src/avx2_kernels.cpp`)

Every kernel has both an AVX2 and a scalar implementation, selected on `__AVX2__`
(set by `-mavx2`/`-march=native` on GCC and Clang, `/arch:AVX2` on MSVC).
`AVX2Kernels::avx2_enabled()` reports which one was compiled in.

| Kernel | Vectorization |
|--------|---------------|
| `matmul_int8` / `matmul_int8_bt` | `vpmovsxbw` widening + `vpmaddwd` multiply-accumulate, two accumulators |
| `relu_int8` | `vpmaxsd` against the zero point |
| `relu_fp32` | `vmaxps` |
| `softmax_fp32` | vectorized max, sum and normalize reductions; scalar `exp` |
| `layer_norm_fp32` | vectorized mean, variance and normalize passes |
| `batch_norm_fp32` | statistics folded into one affine map, vectorized apply |
| `gelu_int8` / `gelu_fp32` | scalar — `tanh` has no AVX2 instruction, and a vector polynomial would trade accuracy for speed |

The INT8 dot product widens int8 operands to int16 and feeds `vpmaddwd`, which is
correct for signed×signed. (`vpmaddubsw` is the more commonly cited instruction but
requires an unsigned operand and saturates.) Overflow headroom is ample: each product
is at most 128·128, so a lane saturates only past an inner dimension of roughly 2²⁰.

`matmul_int8` transposes B internally, which costs `O(k·n)` — the same order as the
whole product when the batch is small. Callers that reuse a weight matrix should
transpose once and call `matmul_int8_bt`; the inference engine does exactly this, and
it is worth roughly 40× on batch-1 latency.

### 3. Tensors (`include/tensor.h`, `src/tensor.cpp`)

```cpp
Tensor {
  DataType: FP32, INT8, INT4
  Shape: arbitrary multi-dimensional
  QuantizationParams: scale, zero_point
}
```

A quantized tensor owns its integer buffer and materializes an FP32 staging buffer
only when `init_random_fp32`, `quantize_from_fp32`, `dequantize_to_fp32` or the
non-const `fp32_data()` needs one.

### 4. Model (`include/model.h`, `src/model.cpp`)

Layers hold named weight and bias tensors. The binary format is versioned and stores,
for every tensor, its shape, dtype, quantization params and an explicit payload
length; loads validate that the declared length matches what the shape allocated,
and reject foreign or truncated files.

### 5. Inference Engine (`include/inference_engine.h`, `src/inference_engine.cpp`)

```cpp
InferenceConfig { use_quantization; compute_dtype; use_avx2; }
InferenceResult { output; inference_time_ms; operations; }
```

`use_quantization` together with `compute_dtype == INT8` selects the integer path;
`quantized_path_active()` reports which path is live. Quantized weights are cached per
layer, so re-quantizing does not dominate repeated calls. `operations` counts
`2 · batch · in_features · out_features` per linear layer.

## Building

Requires CMake 3.16+ and a C++17 compiler. AVX2 is detected automatically — if it is
unavailable the scalar kernels are built instead and results are unchanged.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Configure prints which path was selected:

```
-- AVX2 kernels enabled (-mavx2)
```

`-march=native` is opt-in via `-DQIE_NATIVE=ON`. It is off by default because it bakes
in the build machine's exact ISA, which faults with SIGILL on older machines and breaks
cross-compilation. `-ffast-math` is deliberately not used: it lets the compiler assume
no NaN/Inf, which would break the finite checks guarding softmax and the layer-norm
variance.

### Running

```bash
./build/test_correctness
```

```bash
./build/benchmark
```

```bash
./build/example_inference
```

## Usage

### Basic inference

```cpp
#include "model.h"
#include "inference_engine.h"

using namespace qie;

auto model = std::make_shared<Model>();
model->set_input_shape({1, 128});
model->set_output_shape({1, 10});
// ... add layers ...

InferenceConfig config;
config.use_quantization = true;
config.compute_dtype = DataType::INT8;
auto engine = std::make_shared<InferenceEngine>(model, config);

auto input = std::make_shared<Tensor>(std::vector<int>{8, 128}, DataType::FP32);
input->init_random_fp32(-1.0f, 1.0f);

auto result = engine->infer(input);
std::cout << result.inference_time_ms << " ms, "
          << result.operations << " flops" << std::endl;
```

The batch dimension is taken from the input tensor, not from the layer configuration,
so one engine handles any batch size.

### Quantization

```cpp
std::vector<float> values = {-0.5f, 0.2f, 0.8f, -0.1f};

QuantizationParams params;
auto quantized = Quantizer::quantize_int8(values, params);
auto dequantized = Quantizer::dequantize_int8(quantized, params);
```

## Performance

**There are no pre-baked performance numbers in this README.** Speedups depend on the
CPU, the model shape and the batch size, so the only honest figures are the ones
`./build/benchmark` prints on your machine. It reports FP32 and INT8 latency as the
median of 21 runs after 3 warm-up runs, alongside the accuracy the speedup cost:

```
Batch   FP32 (ms)   INT8 (ms)   Speedup   FP32 GFLOP/s   INT8 GOP/s   Max err (%range)
```

For calibration, on the development machine (MinGW GCC 16.1, `-O2 -mavx2`, a
128→512→512→256→10 MLP, 462k parameters) INT8 ran roughly 6× faster than the FP32
reference path across batch sizes 1–32, with maximum output error near 1% of the
output range. Expect different numbers on different hardware, and note that the FP32
path is a plain scalar loop, so this ratio measures "INT8 AVX2 vs scalar FP32", not
INT8 against a tuned FP32 BLAS.

### Memory compression

| Format | Size per weight | Compression |
|--------|-----------------|-------------|
| FP32   | 4 bytes         | 1.0x        |
| INT8   | 1 byte          | 4.0x        |
| INT4   | 0.5 bytes       | 8.0x        |

These are exact, and the benchmark prints the measured round-trip error per layer
next to them.

## Testing

`src/test_correctness.cpp` runs 58 checks and returns nonzero on failure:

- **Quantization** — round-trip error within half a step; codes span the integer
  range; exact zero survives; all-positive tensors still represent zero; INT4
  odd-length handling
- **Kernels** — the vectorized dot product is bit-exact against a scalar reference
  including the ragged tail; per-channel scales are applied per channel; bias lands
  before requantization; ReLU clamps at the zero point (including negative zero
  points); GELU matches FP32 GELU of the correctly dequantized input; softmax sums to
  1 and stays finite at large inputs; layer norm standardizes despite a large offset
- **Tensor** — quantized tensors can be populated, cloned and dequantized; odd-length
  INT4 keeps its logical size; a default-constructed tensor has defined state
- **Model** — save/load is byte-identical and infers identically; a foreign file is
  rejected rather than parsed
- **Engine** — output shape tracks the input batch and row 0 matches a standalone run
  at batch 1/4/32; FLOP counts scale correctly; the INT8 path tracks FP32 within 5% of
  the output range and is deterministic across calls; layer norm is per sample

Run the suite against the scalar fallback too, to confirm the two paths agree:

```bash
cmake -S . -B build-scalar -DQIE_DISABLE_AVX2=ON && cmake --build build-scalar -j && ./build-scalar/test_correctness
```

## Limitations

- Single-threaded
- CPU only
- Layer types limited to Linear, ReLU, GELU and Norm
- INT4 is implemented for storage and round-trip only; there is no INT4 matmul kernel,
  so `compute_dtype = INT4` falls back to the FP32 path
- Activation quantization is dynamic (computed per call from the actual tensor), not
  calibrated offline from a representative dataset
- The FP32 comparison path is an unoptimized scalar triple loop, so reported speedups
  are not a comparison against a tuned BLAS
- No published accuracy numbers on real networks — the engine has only been validated
  against its own FP32 path on synthetic models

## Future Work

- [ ] Multi-threaded inference
- [ ] Register-blocked matmul (accumulate several output columns per pass)
- [ ] Conv2D and attention layers
- [ ] INT4 compute kernels
- [ ] Offline activation calibration
- [ ] ONNX import/export

## References

1. Jacob et al., *Quantization and Training of Neural Networks for Efficient
   Integer-Arithmetic-Only Inference*, 2018
2. *Intel 64 and IA-32 Architectures Software Developer's Manual*
3. Goto & van de Geijn, *Anatomy of a High-Performance Matrix Multiplication*, 2008

## License

MIT License
