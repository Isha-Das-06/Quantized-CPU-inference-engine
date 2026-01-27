cmake_minimum_required(VERSION 3.16)
project(QuantizedInferenceEngine VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)

# ---------------------------------------------------------------- SIMD support
#
# The kernels select their AVX2 path on __AVX2__ and fall back to scalar code
# otherwise, so a target without AVX2 still builds and still produces identical
# results -- just slower. `-march=native` is deliberately NOT used by default:
# it bakes in the build machine's exact ISA, which crashes with SIGILL on any
# older machine the binary is copied to, and fails outright when cross-compiling
# to a non-x86 target.

set(QIE_SIMD_FLAGS "")

# Force the scalar fallback even on an AVX2-capable host, so the two code paths
# can be tested against each other. Setting -mno-avx2 through CMAKE_CXX_FLAGS
# would not work: the target-level SIMD flags are appended after it and win.
option(QIE_DISABLE_AVX2 "Build the scalar fallback kernels even if AVX2 is available" OFF)

if(QIE_DISABLE_AVX2)
    message(STATUS "AVX2 explicitly disabled -- building scalar fallback kernels")
elseif(MSVC)
    check_cxx_compiler_flag("/arch:AVX2" QIE_HAVE_MSVC_AVX2)
    if(QIE_HAVE_MSVC_AVX2)
        set(QIE_SIMD_FLAGS "/arch:AVX2")
    endif()
else()
    check_cxx_compiler_flag("-mavx2" QIE_HAVE_MAVX2)
    if(QIE_HAVE_MAVX2)
        # Confirm the intrinsics actually compile, not just that the flag parses.
        set(CMAKE_REQUIRED_FLAGS "-mavx2")
        check_cxx_source_compiles("
            #include <immintrin.h>
            int main() {
                __m256i a = _mm256_set1_epi16(2);
                __m256i b = _mm256_madd_epi16(a, a);
                return _mm256_extract_epi32(b, 0) == 8 ? 0 : 1;
            }" QIE_AVX2_INTRINSICS_WORK)
        unset(CMAKE_REQUIRED_FLAGS)

        if(QIE_AVX2_INTRINSICS_WORK)
            set(QIE_SIMD_FLAGS "-mavx2")
        endif()
    endif()
endif()

if(QIE_SIMD_FLAGS)
    message(STATUS "AVX2 kernels enabled (${QIE_SIMD_FLAGS})")
elseif(NOT MSVC)
    # Pin the scalar path so an inherited -march= cannot quietly define __AVX2__.
    check_cxx_compiler_flag("-mno-avx2" QIE_HAVE_NO_MAVX2)
    if(QIE_HAVE_NO_MAVX2)
        set(QIE_SIMD_FLAGS "-mno-avx2")
    endif()
endif()

# Opt-in native tuning for benchmarking on the build machine only.
option(QIE_NATIVE "Tune for the build machine (-march=native); not portable" OFF)
if(QIE_NATIVE AND NOT MSVC)
    check_cxx_compiler_flag("-march=native" QIE_HAVE_NATIVE)
    if(QIE_HAVE_NATIVE)
        list(APPEND QIE_SIMD_FLAGS "-march=native")
    endif()
endif()

# --------------------------------------------------------------------- warnings
if(MSVC)
    set(QIE_WARNINGS /W4)
else()
    set(QIE_WARNINGS -Wall -Wextra)
endif()

# -ffast-math is intentionally absent. It lets the compiler assume no NaN/Inf,
# which breaks the finite checks guarding softmax and the layer-norm variance.

# -------------------------------------------------------------------- targets
set(SOURCES
    src/quantization.cpp
    src/avx2_kernels.cpp
    src/tensor.cpp
    src/model.cpp
    src/inference_engine.cpp
)

add_library(quantized_inference ${SOURCES})
target_include_directories(quantized_inference PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(quantized_inference PUBLIC ${QIE_SIMD_FLAGS} PRIVATE ${QIE_WARNINGS})

add_executable(benchmark src/benchmark.cpp)
target_link_libraries(benchmark PRIVATE quantized_inference)
target_compile_options(benchmark PRIVATE ${QIE_WARNINGS})

add_executable(example_inference src/example.cpp)
target_link_libraries(example_inference PRIVATE quantized_inference)
target_compile_options(example_inference PRIVATE ${QIE_WARNINGS})

enable_testing()
add_executable(test_correctness src/test_correctness.cpp)
target_link_libraries(test_correctness PRIVATE quantized_inference)
target_compile_options(test_correctness PRIVATE ${QIE_WARNINGS})
add_test(NAME correctness COMMAND test_correctness)
