// Y = GELU(X * W1) * W2. Contiguous row-major FP32, no bias.
// Build: see README.md for the CUTLASS include path and GPU compilation target.
// Run: ./mlp [custom|cublas|cutlass]
#include <cuda_runtime.h>
#include "mlp_cublas.h"
#include "mlp_cutlass.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

inline void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
#define MLP_CUDA_CHECK(operation) cuda_check((operation), #operation)

struct DeviceBuffer {
    float* data = nullptr;
    explicit DeviceBuffer(std::size_t count) {
        MLP_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(float)));
    }
    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Event {
    cudaEvent_t handle;
    Event() { MLP_CUDA_CHECK(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

__global__ void gemm_naive_kernel(const float* A, const float* B, float* C,
                                  int rows, int cols, int inner) {
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= rows || col >= cols) return;
    float sum = 0.0f;
    for (int k = 0; k < inner; ++k)
        sum += A[row * inner + k] * B[k * cols + col];
    C[row * cols + col] = sum;
}

__global__ void gelu_kernel(const float* input, float* output, std::size_t count) {
    std::size_t i = std::size_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i < count) {
        float x = input[i];
        output[i] = 0.5f * x * (1.0f + tanhf(
            0.7978845608f * (x + 0.044715f * x * x * x)));
    }
}

void mlp_custom(const Shape& s, const float* X, const float* W1,
                const float* W2, float* A, float* B, float* Y,
                cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid1((s.F + block.x - 1) / block.x, (s.M + block.y - 1) / block.y);
    gemm_naive_kernel<<<grid1, block, 0, stream>>>(X, W1, A, s.M, s.F, s.H);
    MLP_CUDA_CHECK(cudaGetLastError());
    const std::size_t count = std::size_t(s.M) * s.F;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    gelu_kernel<<<blocks, threads, 0, stream>>>(A, B, count);
    MLP_CUDA_CHECK(cudaGetLastError());
    dim3 grid2((s.H + block.x - 1) / block.x, (s.M + block.y - 1) / block.y);
    gemm_naive_kernel<<<grid2, block, 0, stream>>>(B, W2, Y, s.M, s.H, s.F);
    MLP_CUDA_CHECK(cudaGetLastError());
}

float gelu_reference(float x) {
    return 0.5f * x * (1.0f + std::tanh(
        0.7978845608f * (x + 0.044715f * x * x * x)));
}

void gemm_reference(const float* A, const float* B, float* C,
                    int rows, int cols, int inner) {
    for (int row = 0; row < rows; ++row)
        for (int col = 0; col < cols; ++col) {
            double sum = 0.0;
            for (int k = 0; k < inner; ++k)
                sum += static_cast<double>(A[row * inner + k]) * B[k * cols + col];
            C[row * cols + col] = static_cast<float>(sum);
        }
}

std::vector<float> mlp_reference(const Shape& s, const std::vector<float>& X,
                                const std::vector<float>& W1,
                                const std::vector<float>& W2) {
    std::vector<float> hidden(std::size_t(s.M) * s.F);
    std::vector<float> result(std::size_t(s.M) * s.H);
    gemm_reference(X.data(), W1.data(), hidden.data(), s.M, s.F, s.H);
    for (float& value : hidden) value = gelu_reference(value);
    gemm_reference(hidden.data(), W2.data(), result.data(), s.M, s.H, s.F);
    return result;
}

bool check_result(const std::vector<float>& actual, const std::vector<float>& expected) {
    constexpr float atol = 1e-3f, rtol = 1e-3f;
    std::size_t failures = 0;
    float max_abs_error = 0.0f;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        float error = std::abs(actual[i] - expected[i]);
        max_abs_error = std::max(max_abs_error, error);
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
            error > atol + rtol * std::abs(expected[i])) {
            if (failures++ < 5)
                std::cerr << "Mismatch at " << i << ": GPU=" << actual[i]
                          << " reference=" << expected[i] << '\n';
        }
    }
    std::cout << "Max absolute error: " << max_abs_error
              << "; mismatches: " << failures << '\n';
    return failures == 0;
}

int main(int argc, char** argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "custom";
        if (argc > 2 || (backend != "custom" && backend != "cublas" && backend != "cutlass"))
            throw std::invalid_argument("Usage: ./mlp [custom|cublas|cutlass]");
        const Shape s;  // Also validate irregular shapes, e.g. {129, 257, 513}.
        const std::size_t nx = std::size_t(s.M) * s.H;
        const std::size_t nw1 = std::size_t(s.H) * s.F;
        const std::size_t nw2 = std::size_t(s.F) * s.H;
        const std::size_t nh = std::size_t(s.M) * s.F;
        std::vector<float> X(nx), W1(nw1), W2(nw2), actual(nx);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> distribution(-0.1f, 0.1f);
        for (auto* values : {&X, &W1, &W2})
            for (float& value : *values) value = distribution(rng);

        DeviceBuffer dX(nx), dW1(nw1), dW2(nw2), dA(nh), dB(nh), dY(nx);
        MLP_CUDA_CHECK(cudaMemcpy(dX.data, X.data(), nx * sizeof(float), cudaMemcpyHostToDevice));
        MLP_CUDA_CHECK(cudaMemcpy(dW1.data, W1.data(), nw1 * sizeof(float), cudaMemcpyHostToDevice));
        MLP_CUDA_CHECK(cudaMemcpy(dW2.data, W2.data(), nw2 * sizeof(float), cudaMemcpyHostToDevice));
        MLP_CUDA_CHECK(cudaMemset(dA.data, 0xff, nh * sizeof(float)));
        MLP_CUDA_CHECK(cudaMemset(dB.data, 0xff, nh * sizeof(float)));
        MLP_CUDA_CHECK(cudaMemset(dY.data, 0xff, nx * sizeof(float)));

        cudaStream_t stream = nullptr;
        std::unique_ptr<CublasContext> blas;
        if (backend == "cublas") blas = std::make_unique<CublasContext>(stream);
        std::unique_ptr<CutlassContext> cutlass;
        if (backend == "cutlass")
            cutlass = std::make_unique<CutlassContext>(s, dX.data, dW1.data, dW2.data,
                                                     dA.data, dB.data, dY.data, stream);
        auto run = [&] {
            if (backend == "custom")
                mlp_custom(s, dX.data, dW1.data, dW2.data, dA.data, dB.data, dY.data, stream);
            else if (backend == "cublas")
                mlp_cublas(blas->handle(), s, dX.data, dW1.data, dW2.data,
                           dA.data, dB.data, dY.data, stream);
            else
                cutlass->run();
        };

        run();
        MLP_CUDA_CHECK(cudaStreamSynchronize(stream));
        MLP_CUDA_CHECK(cudaMemcpy(actual.data(), dY.data, nx * sizeof(float), cudaMemcpyDeviceToHost));
        if (!check_result(actual, mlp_reference(s, X, W1, W2))) return EXIT_FAILURE;

        constexpr int warmup = 10, iterations = 100;
        for (int i = 0; i < warmup; ++i) run();
        MLP_CUDA_CHECK(cudaStreamSynchronize(stream));
        Event start, stop;
        MLP_CUDA_CHECK(cudaEventRecord(start.handle, stream));
        for (int i = 0; i < iterations; ++i) run();
        MLP_CUDA_CHECK(cudaEventRecord(stop.handle, stream));
        MLP_CUDA_CHECK(cudaEventSynchronize(stop.handle));
        float elapsed_ms = 0.0f;
        MLP_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start.handle, stop.handle));
        std::cout << "backend=" << backend << " M=" << s.M << " H=" << s.H
                  << " F=" << s.F << " average_ms=" << elapsed_ms / iterations;
        if (blas) std::cout << " math=pedantic_fp32";
        if (cutlass) std::cout << " math=simt_fp32 tile=64x64x8 split_k=1";
        std::cout << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
