#pragma once
#include <cuda_runtime.h>
#include <cstddef>

struct Shape {
    int M = 128;
    int H = 256;
    int F = 512;
};

// Defined once in mlp.cu. All backends launch the same kernel directly.
__global__ void gelu_kernel(const float* input, float* output, std::size_t count);
